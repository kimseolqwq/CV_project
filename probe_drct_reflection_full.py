"""Independent whole-image quality test of reflected keys using official PyTorch DRCT."""

import argparse
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import scaled_dot_product_attention

from evaluate_set14 import luminance, metrics
from reflection_key_geometry import WINDOW, reflection_geometry


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence/drct-fused-attention/phase-ascend-dec03/phase-scan"
ARCH_SHA = "d70fee3763fab71fc8af44f0a476ebd847de1b10d4da110323df803904de18ca"
WEIGHT_SHA = "a99044c0275699d1a296ae21b8f322fa8c65d7b9be2213ee2a3dcc280ab8d64b"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_official(architecture, weights):
    from torchvision.transforms import functional

    if digest(architecture) != ARCH_SHA or digest(weights) != WEIGHT_SHA:
        raise ValueError("Official DRCT source or public EMA checkpoint changed")
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    spec = importlib.util.spec_from_file_location("official_drct", architecture)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.DRCT(upscale=4, in_chans=3, img_size=64, window_size=WINDOW, gc=32,
                        img_range=1., depths=[6]*12, embed_dim=180, num_heads=[6]*12,
                        mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["params_ema"],
                          strict=True)
    return model.eval(), module.SwinTransformerBlock


class ShapeAttention:
    def __init__(self, chunk, device):
        self.chunk = chunk
        self.device = device
        self.screen_reflection = False
        self.geometry = {}

    def prepare(self, height, width):
        self.geometry = {shift: tuple(torch.from_numpy(array).to(self.device)
                                      for array in reflection_geometry(height, width, shift))
                         for shift in (0, WINDOW // 2)}

    def attach(self, model, block_type):
        for block in model.modules():
            if isinstance(block, block_type):
                attention = block.attn
                weights = attention.relative_position_bias_table
                indices = attention.relative_position_index.flatten()
                bias = weights[indices].view(WINDOW**2, WINDOW**2, -1).permute(2, 0, 1).contiguous()

                def forward(cell, x, mask=None, *, shift=block.shift_size, position=bias):
                    return self.attention(cell, x, shift, position)

                attention.forward = MethodType(forward, attention)
                # The chunked attention uses the equivalent component labels.
                block.calculate_mask = lambda shape: torch.empty(0, device=self.device)

    def attention(self, cell, tokens, shift, bias):
        windows, length, channels = tokens.shape
        labels, excluded = self.geometry[shift]
        if labels.shape != (windows, length):
            raise ValueError("This whole-image probe expects batch size one")
        chunks = []
        for i in range(0, windows, self.chunk):
            j = min(i + self.chunk, windows)
            part = tokens[i:j]
            qkv = cell.qkv(part).reshape(j-i, length, 3, cell.num_heads, channels // cell.num_heads)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
            group = labels[i:j]
            blocked = group[:, :, None] != group[:, None, :]
            if self.screen_reflection:
                blocked = blocked | excluded[i:j, None, :]
            position = bias - 100 * blocked[:, None].to(query.dtype)
            mixed = scaled_dot_product_attention(query, key, value, attn_mask=position, scale=cell.scale)
            mixed = mixed.transpose(1, 2).reshape(j-i, length, channels)
            chunks.append(cell.proj(mixed))
        return torch.cat(chunks, dim=0)


def input_rgb(low, device):
    height, width = low.shape[:2]
    padded = np.pad(low, ((0, (-height) % WINDOW), (0, (-width) % WINDOW), (0, 0)), mode="reflect")
    data = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    return torch.from_numpy(data).to(device)


def decode(output, height, width):
    rgb = output[0, :, :4*height, :4*width].permute(1, 2, 0).cpu().numpy()
    if not np.isfinite(rgb).all():
        raise ArithmeticError("Nonfinite prediction")
    return Image.fromarray(np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8))


def save_record(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "architecture", "weights", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--edge-crop", type=int, help="score a bottom-right crop with the original window phase")
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.edge_crop is not None and args.edge_crop < 3*WINDOW:
        parser.error("--edge-crop must allow at least three windows")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable. Choose --device cpu to run the same quality probe.")
    torch.set_num_threads(3)
    plan = EVIDENCE / "window-phase-plan.json"
    reference = EVIDENCE / "window-phase-ascend.json"
    cases = json.loads(plan.read_text())["rows"]
    prior = json.loads(reference.read_text())["rows"]
    fingerprint = {"device": args.device, "torch": str(torch.__version__), "chunk": args.chunk,
                   "edge_crop_bound": args.edge_crop,
                   "source_sha256": digest(Path(__file__)),
                   "geometry_sha256": digest(ROOT / "reflection_key_geometry.py"),
                   "div2k_plan_sha256": digest(plan), "ascend_reference_sha256": digest(reference),
                   "official_arch_sha256": ARCH_SHA, "ema_sha256": WEIGHT_SHA}
    if args.output.exists():
        record = json.loads(args.output.read_text())
        if record["provenance"] != fingerprint:
            raise ValueError("Existing journal uses a different configuration")
    else:
        record = {"provenance": fingerprint, "rows": {}}
    model, block_type = load_official(args.architecture, args.weights)
    model = model.to(args.device)
    attention = ShapeAttention(args.chunk, args.device)
    rng = np.random.default_rng(1205)
    sample = rng.integers(0, 256, (29, 37, 3), dtype=np.uint8)
    inputs = input_rgb(sample, args.device)
    smoke = model(inputs).cpu().numpy()
    attention.attach(model, block_type)
    attention.prepare(*sample.shape[:2])
    actual = model(inputs).cpu().numpy()
    np.testing.assert_allclose(actual, smoke, atol=2e-5, rtol=0)
    record["baseline_smoke_max_abs"] = float(np.max(np.abs(actual-smoke)))
    save_record(args.output, record)

    for key, entry in cases.items():
        if key in record["rows"]:
            continue
        with Image.open(args.data / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png") as image:
            low = np.asarray(image.convert("RGB"))
        with Image.open(args.data / f"DIV2K_valid_HR/{key}.png") as image:
            high = image.convert("RGB")
        if (sha256(low.tobytes()).hexdigest() != entry["lr_sha256"]
                or sha256(high.tobytes()).hexdigest() != entry["hr_sha256"]):
            raise ValueError(f"{key}: fixed dataset pixels changed")
        full_height, full_width = low.shape[:2]
        top = left = 0
        if args.edge_crop is not None:
            top, left = [max(0, (size-args.edge_crop+WINDOW-1)//WINDOW*WINDOW)
                         for size in (full_height, full_width)]
            low = low[top:, left:]
            high = high.crop((4*left, 4*top, 4*full_width, 4*full_height))
        height, width = low.shape[:2]
        attention.prepare(height, width)
        inputs = input_rgb(low, args.device)
        truth = luminance(high)[4:-4, 4:-4]
        band = np.zeros(truth.shape, dtype=bool)
        band[-(4*WINDOW-4):] = True
        band[:, -(4*WINDOW-4):] = True
        row = {"lr_hw":[height, width], "lr_top_left":[top, left], "arms":{}}
        for name in ("original", "real_keys_only"):
            attention.screen_reflection = name == "real_keys_only"
            sr = decode(model(inputs), height, width)
            scores = list(map(float, metrics(high, sr)))
            error = (luminance(sr)[4:-4, 4:-4] - truth)**2
            row["arms"][name] = {"scores": scores, "sr_sha256":sha256(sr.tobytes()).hexdigest(),
                                 "pad_side_mse_y":float(error[band].mean()),
                                 "remaining_mse_y":float(error[~band].mean())}
            if name == "original" and args.edge_crop is None:
                delta = scores[0] - prior[key]["original"][0]
                if abs(delta) > 0.002:
                    raise ValueError(f"{key}: reference PSNR difference {delta:.6f} dB")
                row["original_minus_ascend_psnr"] = delta
            print(key, name, scores, flush=True)
        record["rows"][key] = row
        save_record(args.output, record)
    paired = np.array([np.subtract(r["arms"]["real_keys_only"]["scores"], r["arms"]["original"]["scores"])
                       for r in record["rows"].values()])
    draws = np.random.default_rng(1205).integers(0, len(paired), (20000, len(paired)))
    interval = np.quantile(paired[draws, 0].mean(axis=1), [0.025, 0.975]).tolist()
    record["summary"] = {"mean_delta": paired.mean(axis=0).tolist(),
                         "psnr_95_percent_interval": interval,
                         "psnr_wins": int((paired[:, 0] > 0).sum()),
                         "psnr_mean_without_best": float(np.sort(paired[:, 0])[:-1].mean())}
    save_record(args.output, record)
    print("REFLECTION_FULL_COMPLETE", digest(args.output), record["summary"], flush=True)


if __name__ == "__main__":
    main()
