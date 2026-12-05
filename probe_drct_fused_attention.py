"""Measure whether Ascend can run two real DRCT views within the baseline latency."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model
from train_div2k import load_pair


IDS = ("0811", "0841", "0871", "0891")
TIMED = ("0811", "0891")
TIMING_ARMS = ("original", "fused_single", "fused_dual")


class FusedWindowAttention(nn.Cell):
    """Keep learned parameters intact and avoid materializing the attention scores."""

    def __init__(self, original):
        super().__init__()
        self.qkv = original.qkv
        self.proj = original.proj
        self.relative_position_bias_table = original.relative_position_bias_table
        self.heads = original.heads
        self.scale = original.scale
        self.head_width = self.proj.in_channels // self.heads
        self.padding = (-self.head_width) % 16

    def construct(self, tokens, indices, mask):
        batch_windows, n, channels = tokens.shape
        qkv = self.qkv(tokens).reshape(batch_windows, n, 3, self.heads, self.head_width)
        packed = qkv.transpose(2, 0, 3, 1, 4).astype(ms.float16)
        if self.padding:
            packed = ops.pad(packed, (0, self.padding))
        q, k, v = ops.unbind(packed, dim=0)
        # This Ascend kernel scales the positional term together with QK.
        # Precompensate so the effective logits are QK * scale + learned bias.
        bias = ops.gather(self.relative_position_bias_table / self.scale, indices, 0)
        bias = bias.transpose(2, 0, 1).expand_dims(0).astype(ms.float16)
        attended = ops.flash_attention_score(
            q, k, v, self.heads, real_shift=bias, attn_mask=mask,
            scalar_value=self.scale, input_layout="BNSD",
        )
        valid = attended[..., :self.head_width].astype(tokens.dtype)
        return self.proj(valid.swapaxes(1, 2).reshape(batch_windows, n, channels))


def check_attention(model):
    """Test actual position tables, masked windows and all five head widths."""
    rng = np.random.default_rng(1203)
    n = WINDOW**2
    full_mask = shifted_mask(2 * WINDOW, 2 * WINDOW)
    mask = ms.Tensor(full_mask)
    blocked = ms.Tensor(full_mask[:, None] < 0)
    checks = []
    for block in model.layers[0].blocks:
        source = block.attn
        fused = FusedWindowAttention(source)
        tokens = ms.Tensor(rng.normal(0, 1, (len(full_mask), n, source.proj.in_channels)).astype(np.float32))
        for shifted in (False, True):
            expected = source(tokens, model.indices, mask if shifted else None).asnumpy()
            actual = fused(tokens, model.indices, blocked if shifted else None).asnumpy()
            error = actual - expected
            peak = float(np.abs(error).max())
            normalized = float(np.linalg.norm(error) / max(np.linalg.norm(expected), 1e-8))
            if not np.isfinite(error).all() or normalized > 0.01:
                raise ValueError(f"Attention parity failed for head width {fused.head_width}, "
                                 f"shifted={shifted}: {normalized}")
            checks.append({"head_width": fused.head_width, "shifted": shifted,
                           "max_abs": peak, "relative_l2": normalized})
    return checks


def prepare_masks(shape):
    additive = shifted_mask(*shape)
    blocked = additive[:, None] < 0
    return (ms.Tensor(additive), ms.Tensor(blocked),
            ms.Tensor(np.concatenate((blocked, blocked), axis=0)))


def infer(model, low, masks, fused=False, dual=False):
    h, w = low.shape[:2]
    original = reflect_pad_rgb(low)
    if dual:
        rotated = reflect_pad_rgb(low[::-1, ::-1])
        image = np.stack((original, rotated))
    else:
        image = original[None]
    inputs = np.ascontiguousarray(image.transpose(0, 3, 1, 2), dtype=np.float32) / 255
    additive, single_mask, dual_mask = masks
    if dual and not fused:
        # Run sequentially to avoid storing an explicit second attention surface.
        first = model(ms.Tensor(inputs[:1]), additive)[0, :, :4*h, :4*w]
        second = model(ms.Tensor(inputs[1:]), additive)[0, :, :4*h, :4*w]
    else:
        mask = (dual_mask if dual else single_mask) if fused else additive
        both = model(ms.Tensor(inputs), mask)[:, :, :4*h, :4*w]
        first = both[0]
        second = both[1] if dual else None
    if dual:
        first = (first + ops.reverse(second, (1, 2))) * 0.5
    prediction = first.asnumpy().transpose(1, 2, 0)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite DRCT prediction")
    return np.rint(255 * np.clip(prediction, 0, 1)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--operator-only", action="store_true")
    args = parser.parse_args()
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    prior = args.prior
    kernel = prior / "kit/upsample-interior.npz"
    original_ckpt, folded_ckpt = prior / "drct-l-ema.ckpt", prior / "teacher-folded.ckpt"
    folds = json.loads((prior / "kit/drct_projection_fold_cpu.json").read_text())
    polyphase = json.loads((prior / "kit/drct_upsample_fold_probe_cpu.json").read_text())
    for file, expected in ((original_ckpt, folds["original_sha256"]),
                           (folded_ckpt, folds["folded_sha256"]),
                           (kernel, polyphase["coefficients_sha256"])):
        if digest(file) != expected:
            raise ValueError(f"Unexpected asset: {file}")
    fused = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded_ckpt), kernel)
    record = {"device": "Ascend", "mindspore": ms.__version__, "code_sha256": digest(Path(__file__)),
              "weights": {p.name: digest(p) for p in (original_ckpt, folded_ckpt, kernel)},
              "operator_checks": check_attention(fused), "rows": {}}
    save_record(args.output, record)
    print("OPERATOR_CHECKS", record["operator_checks"], flush=True)
    if args.operator_only:
        return
    count_fused = sum(p.size for p in fused.trainable_params())
    for layer in fused.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    fused.set_train(False)
    if sum(p.size for p in fused.trainable_params()) != count_fused:
        raise ValueError("Attention substitution changed the parameter count")
    original = load_model(DRCTLarge(), original_ckpt)
    explicit = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded_ckpt), kernel)
    record["parameters"] = {"original": sum(p.size for p in original.trainable_params()),
                            "fused": count_fused}
    arms = {
        "original": (original, False, False),
        "folded_single": (explicit, False, False),
        "folded_dual": (explicit, False, True),
        "fused_single": (fused, True, False),
        "fused_dual": (fused, True, True),
    }
    images = json.loads((args.experiment / "images.json").read_text())
    val = args.experiment / "val"
    for key in IDS:
        low, high = load_pair(val / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                              val / f"DIV2K_valid_HR/{key}.png")
        for name, image in (("lr", low), ("hr", high)):
            if sha256(image.tobytes()).hexdigest() != images[key][name]:
                raise ValueError(f"Unexpected {name} pixels for {key}")
        shape = tuple(size + (-size) % WINDOW for size in low.shape[:2])
        ms.runtime.synchronize()
        start = perf_counter()
        masks = prepare_masks(shape)
        ms.runtime.synchronize()
        row = {"lr_hw": list(low.shape[:2]), "mask_preparation_ms": 1e3 * (perf_counter() - start),
               "scores": {}, "times_ms": {}, "median_ms": {}}
        reference = Image.fromarray(high)

        def prediction(name):
            model, fused_attn, dual = arms[name]
            return infer(model, low, masks, fused_attn, dual)

        for name in arms:
            sr = prediction(name)
            row["scores"][name] = list(map(float, metrics(reference, Image.fromarray(sr))))
            print(key, name, row["scores"][name], flush=True)
        if key in TIMED:
            row["times_ms"] = {name: [] for name in TIMING_ARMS}
            for i in range(8):
                order = TIMING_ARMS[i % 3:] + TIMING_ARMS[:i % 3]
                for name in order:
                    ms.runtime.synchronize()
                    start = perf_counter()
                    prediction(name)
                    ms.runtime.synchronize()
                    if i >= 2:
                        row["times_ms"][name].append(1e3 * (perf_counter() - start))
            row["median_ms"] = {name: median(times) for name, times in row["times_ms"].items()}
        record["rows"][key] = row
        save_record(args.output, record)
        print(key, row["median_ms"], flush=True)
    record["means"] = {
        name: np.mean([row["scores"][name] for row in record["rows"].values()], axis=0).tolist()
        for name in arms
    }
    save_record(args.output, record)
    print("FUSED_ATTENTION_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
