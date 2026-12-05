"""Check the frozen bias cache with real weights and CPU attention emulation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW
from drct_polyphase_tail import install_polyphase_tail
from probe_drct_cached_bias import CachedBiasAttention
from probe_drct_fused_attention import FusedWindowAttention, infer, prepare_masks
from region_pilot import digest, load_model


def emulate_attention(query, key, value, head_num, *, real_shift, attn_mask, scalar_value, input_layout):
    assert input_layout == "BNSD" and query.shape[1] == head_num
    q, k, v = (x.asnumpy().astype(np.float32) for x in (query, key, value))
    scores = (q @ k.swapaxes(-1, -2) + real_shift.asnumpy()) * np.float32(scalar_value)
    if attn_mask is not None:
        scores = np.where(attn_mask.asnumpy(), np.float32(-10000), scores)
    scores -= scores.max(axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= scores.sum(axis=-1, keepdims=True)
    return ms.Tensor((scores @ v).astype(np.float16))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE, runtime_num_threads=3)
    project = args.root
    assets = project / "runs/drct-fold-projections"
    weights = assets / "teacher-folded.ckpt"
    kernel = assets / "upsample-interior.npz"
    kit = project / "runs/drct-polyphase-device-kit"
    fold = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    if digest(weights) != fold["folded_sha256"] or digest(kernel) != tail["coefficients_sha256"]:
        raise ValueError("Weights or kernel do not match Ascend experiment")
    direct = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), weights), kernel)
    cached = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), weights), kernel)
    bias_bytes = 0
    blocks = 0
    for direct_layer, cached_layer in zip(direct.layers, cached.layers):
        for direct_block, cached_block in zip(direct_layer.blocks, cached_layer.blocks):
            direct_block.attn = base = FusedWindowAttention(direct_block.attn)
            cached_block.attn = cache = CachedBiasAttention(cached_block.attn, cached.indices)
            table = base.relative_position_bias_table.asnumpy() / np.float32(base.scale)
            expected = table[direct.indices.asnumpy()].transpose(2, 0, 1)[None].astype(np.float16)
            # Check the cache against both the independent CPU expression and the runtime path.
            actual = cache.bias.asnumpy()
            runtime = ops.gather(base.relative_position_bias_table / base.scale, direct.indices, 0)
            reference = runtime.transpose(2, 0, 1).expand_dims(0).astype(ms.float16).asnumpy()
            np.testing.assert_array_equal(reference.view(np.uint16), actual.view(np.uint16))
            np.testing.assert_allclose(expected.astype(np.float32), actual.astype(np.float32), atol=0.016, rtol=0.001)
            bias_bytes += actual.nbytes
            blocks += 1
    for model in (direct, cached):
        model.set_train(False)
    params = [sum(p.size for p in model.trainable_params()) for model in (direct, cached)]
    assert blocks == 60 and bias_bytes == 33 * 1024**2 and params == [23565039, 23565039]

    primitive = ops.flash_attention_score
    ops.flash_attention_score = emulate_attention
    rows = {}
    try:
        for key, size in (("0811", (29, 37)), ("0891", (32, 48))):
            lr = project / f"data/DIV2K/DIV2K_valid_LR_bicubic/X4/{key}x4.png"
            with Image.open(lr) as file:
                image = np.asarray(file.convert("RGB"))
            h, w = size
            y, x = (image.shape[0] - h) // 2, (image.shape[1] - w) // 2
            patch = image[y:y+h, x:x+w]
            padded = tuple(n + (-n) % WINDOW for n in size)
            masks = prepare_masks(padded)
            row = {"lr_hw": list(size), "lr_rgb_sha256": sha256(patch.tobytes()).hexdigest(), "views": {}}
            for label, dual in (("single", False), ("dual", True)):
                before = infer(direct, patch, masks, fused=True, dual=dual)
                after = infer(cached, patch, masks, fused=True, dual=dual)
                np.testing.assert_array_equal(before, after)
                row["views"][label] = {"rgb_values": before.size, "changed": 0,
                                       "rgb_sha256": sha256(after.tobytes()).hexdigest()}
            rows[key] = row
            print(key, row["views"], flush=True)
    finally:
        ops.flash_attention_score = primitive
    record = {"device": "CPU, NumPy emulation of fused attention", "mindspore": ms.__version__,
              "blocks_bitwise_equal": blocks, "bias_cache_bytes": bias_bytes, "parameters": params[0],
              "weights_sha256": digest(weights), "kernel_sha256": digest(kernel),
              "cached_source_sha256": digest(project / "CV_project/probe_drct_cached_bias.py"),
              "rows": rows}
    with args.output.open("x") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
