"""Measure fixed relative position bias caching on one Ascend card."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from mindspore import ops
import numpy as np

from drct_l import DRCTLarge, WINDOW
from drct_polyphase_tail import install_polyphase_tail
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, infer, prepare_masks
from region_pilot import digest, load_model
from train_div2k import load_pair


class CachedBiasAttention(FusedWindowAttention):
    def __init__(self, original, indices):
        super().__init__(original)
        bias = ops.gather(self.relative_position_bias_table / self.scale, indices, 0)
        self.bias = bias.transpose(2, 0, 1).expand_dims(0).astype(ms.float16)

    def construct(self, tokens, indices, mask):
        windows, length, channels = tokens.shape
        qkv = self.qkv(tokens).reshape(windows, length, 3, self.heads, self.head_width)
        packed = qkv.transpose(2, 0, 3, 1, 4).astype(ms.float16)
        if self.padding:
            packed = ops.pad(packed, (0, self.padding))
        q, k, v = ops.unbind(packed, dim=0)
        mixed = ops.flash_attention_score(
            q, k, v, self.heads, real_shift=self.bias, attn_mask=mask,
            scalar_value=self.scale, input_layout="BNSD",
        )
        active = mixed[..., :self.head_width].astype(tokens.dtype)
        return self.proj(active.swapaxes(1, 2).reshape(windows, length, channels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output path")
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    kit = args.prior / "kit"
    fold = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    raw_path = args.prior / "drct-l-ema.ckpt"
    folded_path = args.prior / "teacher-folded.ckpt"
    kernel = kit / "upsample-interior.npz"
    for path, expected in ((raw_path, fold["original_sha256"]), (folded_path, fold["folded_sha256"]),
                           (kernel, tail["coefficients_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"Unexpected checkpoint or kernel: {path}")

    original = load_model(DRCTLarge(), raw_path)
    fused = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded_path), kernel)
    cached = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded_path), kernel)
    for layer in fused.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    ms.runtime.synchronize()
    start = perf_counter()
    cache_bytes = 0
    for layer in cached.layers:
        for block in layer.blocks:
            block.attn = CachedBiasAttention(block.attn, cached.indices)
            cache_bytes += block.attn.bias.size * 2
    ms.runtime.synchronize()
    cache_setup_ms = 1000 * (perf_counter() - start)
    fused.set_train(False)
    cached.set_train(False)
    metadata = json.loads((args.experiment / "images.json").read_text())
    arms = {"original": (original, False, False),
            "fused_single": (fused, True, False), "cached_single": (cached, True, False),
            "fused_dual": (fused, True, True), "cached_dual": (cached, True, True)}
    params = {name: sum(p.size for p in arm[0].trainable_params()) for name, arm in arms.items()}
    if params["fused_single"] != params["cached_single"]:
        raise ValueError("Caching must preserve learned parameter counts")
    record = {"device": "Ascend", "mindspore": ms.__version__, "source_sha256": digest(Path(__file__)),
              "cache_bytes": cache_bytes, "cache_setup_ms": cache_setup_ms, "parameters": params, "rows": {}}
    for key in ("0811", "0891"):
        root = args.experiment / "val"
        low, high = load_pair(root / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                              root / f"DIV2K_valid_HR/{key}.png")
        if any(sha256(value.tobytes()).hexdigest() != metadata[key][kind]
               for kind, value in (("lr", low), ("hr", high))):
            raise ValueError(f"Image sampling changed for {key}")
        shape = tuple(size + (-size) % WINDOW for size in low.shape[:2])
        masks = prepare_masks(shape)

        def predict(name):
            model, use_fused, dual = arms[name]
            return infer(model, low, masks, use_fused, dual)

        for views in ("single", "dual"):
            np.testing.assert_array_equal(predict(f"fused_{views}"), predict(f"cached_{views}"))
        times = {name: [] for name in arms}
        order = list(arms)
        for step in range(8):
            offset = step % len(arms)
            for name in order[offset:] + order[:offset]:
                ms.runtime.synchronize()
                begin = perf_counter()
                predict(name)
                ms.runtime.synchronize()
                if step >= 2:
                    times[name].append(1000 * (perf_counter() - begin))
        record["rows"][key] = {"lr_hw": list(low.shape[:2]), "times_ms": times,
                               "median_ms": {name: median(samples) for name, samples in times.items()},
                               "uint8_output_equal": {"single": True, "dual": True}}
        save_record(args.output, record)
        print(key, record["rows"][key]["median_ms"], flush=True)
    print("CACHED_BIAS_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
