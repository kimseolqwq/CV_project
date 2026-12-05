"""Test whether FP16 dense layers make real dual-view DRCT affordable on Ascend."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from mindspore import nn
from PIL import Image

from drct_l import DRCTLarge, WINDOW
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, infer, prepare_masks
from region_pilot import digest, load_model
from train_div2k import load_pair


class HalfDense(nn.Cell):
    def __init__(self, original):
        super().__init__()
        if original.activation_flag:
            raise ValueError("FP16 probe only supports bare affine layers")
        bias = original.bias.astype(ms.float16) if original.has_bias else None
        self.affine = nn.Dense(original.in_channels, original.out_channels,
                               weight_init=original.weight.astype(ms.float16), bias_init=bias,
                               has_bias=original.has_bias, dtype=ms.float16)

    def construct(self, features):
        return self.affine(features.astype(ms.float16)).astype(features.dtype)


def install_half_dense(model):
    count = 0
    for _, parent in tuple(model.cells_and_names()):
        for name, layer in tuple(parent.name_cells().items()):
            if layer is not parent and isinstance(layer, nn.Dense):
                setattr(parent, name, HalfDense(layer))
                count += 1
    if count != 300:
        raise ValueError(f"Expected 60 blocks with five dense layers, found {count}")
    return count


def folded_fused(checkpoint, kernel):
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), checkpoint), kernel)
    for layer in model.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    kit = args.prior / "kit"
    raw = args.prior / "drct-l-ema.ckpt"
    folded = args.prior / "teacher-folded.ckpt"
    kernel = kit / "upsample-interior.npz"
    fold_info = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail_info = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    paths = {"original": raw, "folded": folded, "kernel": kernel}
    artifact_hashes = {name: digest(path) for name, path in paths.items()}
    if artifact_hashes != {"original": fold_info["original_sha256"], "folded": fold_info["folded_sha256"],
                           "kernel": tail_info["coefficients_sha256"]}:
        raise ValueError("Frozen checkpoint or kernel differs")

    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    original = load_model(DRCTLarge(), raw)
    full = folded_fused(folded, kernel)
    half = folded_fused(folded, kernel)
    dense_layers = install_half_dense(half)
    for model in (original, full, half):
        model.set_train(False)
    variants = {"original": (original, False, False), "fused_single": (full, True, False),
                "half_single": (half, True, False), "fused_dual": (full, True, True),
                "half_dual": (half, True, True)}
    parameters = {name: sum(p.size for p in model.trainable_params())
                  for name, (model, _, _) in variants.items()}
    if parameters["half_single"] != parameters["fused_single"]:
        raise ValueError("Casting changed the learned parameter count")
    record = {"device": "Ascend", "mindspore": ms.__version__, "source_sha256": digest(Path(__file__)),
              "artifact_sha256": artifact_hashes, "parameters": parameters,
              "fp16_dense_layers": dense_layers, "rows": {}}
    root = args.experiment / "val"
    plan = json.loads((args.experiment / "images.json").read_text())
    for key in ("0811", "0891"):
        low, high = load_pair(root / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                              root / f"DIV2K_valid_HR/{key}.png")
        for kind, pixels in (("lr", low), ("hr", high)):
            if sha256(pixels.tobytes()).hexdigest() != plan[key][kind]:
                raise ValueError(f"Changed {key} {kind} pixels")
        padding = tuple(size + (-size) % WINDOW for size in low.shape[:2])
        masks = prepare_masks(padding)

        def predict(name):
            model, fused, dual = variants[name]
            return infer(model, low, masks, fused=fused, dual=dual)

        reference = Image.fromarray(high)
        hist = {name: [] for name in variants}
        scores = {name: list(map(float, metrics(reference, Image.fromarray(predict(name)))))
                  for name in variants}
        order = list(variants)
        for step in range(8):
            offset = step % len(order)
            for name in order[offset:] + order[:offset]:
                ms.runtime.synchronize()
                start = perf_counter()
                predict(name)
                ms.runtime.synchronize()
                if step >= 2:
                    hist[name].append(1000 * (perf_counter() - start))
        record["rows"][key] = {"lr_hw": list(low.shape[:2]), "scores": scores, "times_ms": hist,
                               "median_ms": {name: median(rows) for name, rows in hist.items()}}
        save_record(args.output, record)
        print(key, record["rows"][key], flush=True)
    print("FP16_DENSE_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
