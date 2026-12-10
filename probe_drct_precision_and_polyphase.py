"""Hardware deployment optimization probe on Ascend 910B4:
1. Batched-border 5x5 PolyphaseTail (4 border launches -> 2, exact math parity).
2. Pre-computed static relative position bias (removes 60 ops.gather+div+transpose per forward).
3. Fair same-card Selective BF16 / FP16 mixed-precision comparison on BOTH Original DRCT-L & Folded-DRCT-TOD.
4. Fixed-shape @ms.jit compiled static-graph throughput probe (64x64 and 128x128 LR).
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from audit_specialists_and_memory import MEMORY_TARGETS, _cur_bytes, _param_bytes, _peak_bytes, _reset_peak, _sync
from drct_l import DRCTLarge, WINDOW, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import PolyphaseTail, install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, infer as fused_infer, prepare_masks
from region_pilot import digest, load_model


class BatchedPolyphaseTail(nn.Cell):
    """Exact 5x5 polyphase interior + batched (top+bottom) and (left+right) finite-boundary calls."""

    def __init__(self, tail: PolyphaseTail):
        super().__init__()
        self.original = tail.original
        self.interior = tail.interior

    def construct(self, features):
        h, w = features.shape[-2:]
        if h <= 4 or w <= 4 or 8 * (h + w) * 764928 + (h - 4) * (w - 4) * 76800 >= h * w * 764928:
            return self.original(features)
        b = features.shape[0]
        tb = self.original(ops.concat((features[:, :, :4, :], features[:, :, -4:, :]), axis=0))
        top = tb[:b, :, :8, :]
        bottom = tb[b:, :, -8:, :]
        lr = self.original(ops.concat((features[:, :, :, :4], features[:, :, :, -4:]), axis=0))
        left = lr[:b, :, 8:-8, :8]
        right = lr[b:, :, 8:-8, -8:]
        middle = ops.concat((left, self.interior(features), right), axis=3)
        return ops.concat((top, middle, bottom), axis=2)


def _cast_cell_params(cell: nn.Cell, compute_dtype):
    """Replace Dense/Conv2d weight & bias parameters with native low-precision Parameters (zero runtime weight cast)."""
    if compute_dtype == ms.float32:
        return
    if hasattr(cell, "weight") and cell.weight is not None:
        cell.weight = ms.Parameter(ms.Tensor(cell.weight.asnumpy(), dtype=compute_dtype), name=cell.weight.name)
    if hasattr(cell, "bias") and cell.bias is not None:
        cell.bias = ms.Parameter(ms.Tensor(cell.bias.asnumpy(), dtype=compute_dtype), name=cell.bias.name)


def _safe_param_bytes(model: nn.Cell) -> int:
    total = 0
    for p in model.get_parameters():
        bpe = 2 if p.dtype in (ms.float16, ms.bfloat16) else (1 if p.dtype in (ms.int8, ms.uint8, ms.bool_) else 4)
        total += int(p.size) * bpe
    return total


class CachedWindowAttention(nn.Cell):
    """Explicit WindowAttention with pre-gathered relative position bias and optional low-precision compute."""

    def __init__(self, orig, indices: ms.Tensor, compute_dtype=ms.float32):
        super().__init__()
        self.heads = orig.heads
        self.scale = orig.scale
        self.compute_dtype = compute_dtype
        self.qkv = orig.qkv
        self.proj = orig.proj
        _cast_cell_params(self.qkv, compute_dtype)
        _cast_cell_params(self.proj, compute_dtype)
        bias = ops.gather(orig.relative_position_bias_table, indices, 0).transpose(2, 0, 1)
        self.cached_bias = ms.Tensor(bias.asnumpy(), dtype=ms.float32)

    def construct(self, tokens, indices, mask):
        windows, n, width = tokens.shape
        if self.compute_dtype != ms.float32:
            qkv = self.qkv(tokens.astype(self.compute_dtype)).reshape(windows, n, 3, self.heads, width // self.heads)
            q, k, v = ops.unbind(qkv.transpose(2, 0, 3, 1, 4), dim=0)
            attention = ops.matmul(q.astype(ms.float32) * self.scale, k.astype(ms.float32).swapaxes(-1, -2))
        else:
            qkv = self.qkv(tokens).reshape(windows, n, 3, self.heads, width // self.heads)
            q, k, v = ops.unbind(qkv.transpose(2, 0, 3, 1, 4), dim=0)
            attention = ops.matmul(q * self.scale, k.swapaxes(-1, -2))
        attention = attention + self.cached_bias
        if mask is not None:
            attention = attention.reshape(-1, mask.shape[0], self.heads, n, n)
            attention = (attention + mask[None, :, None, :, :]).reshape(windows, self.heads, n, n)
        probs = ops.softmax(attention, axis=-1)
        if self.compute_dtype != ms.float32:
            mixed = ops.matmul(probs.astype(self.compute_dtype), v)
            return self.proj(mixed.swapaxes(1, 2).reshape(windows, n, width)).astype(ms.float32)
        mixed = ops.matmul(probs, v)
        return self.proj(mixed.swapaxes(1, 2).reshape(windows, n, width))


class CachedFusedWindowAttention(nn.Cell):
    """FusedWindowAttention with pre-gathered FP16 bias and optional BF16/FP16 linear projections."""

    def __init__(self, orig, indices: ms.Tensor, compute_dtype=ms.float32):
        super().__init__()
        self.heads = orig.heads
        self.scale = orig.scale
        self.compute_dtype = compute_dtype
        self.qkv = orig.qkv
        self.proj = orig.proj
        _cast_cell_params(self.qkv, compute_dtype)
        _cast_cell_params(self.proj, compute_dtype)
        self.head_width = self.proj.in_channels // self.heads
        self.padding = (-self.head_width) % 16
        bias = ops.gather(orig.relative_position_bias_table / self.scale, indices, 0)
        bias = bias.transpose(2, 0, 1).expand_dims(0)
        self.cached_bias_f16 = ms.Tensor(bias.asnumpy(), dtype=ms.float16)

    def construct(self, tokens, indices, mask):
        batch_windows, n, channels = tokens.shape
        x = tokens.astype(self.compute_dtype) if self.compute_dtype != ms.float32 else tokens
        qkv = self.qkv(x).reshape(batch_windows, n, 3, self.heads, self.head_width)
        packed = qkv.transpose(2, 0, 3, 1, 4).astype(ms.float16)
        if self.padding:
            packed = ops.pad(packed, (0, self.padding))
        q, k, v = ops.unbind(packed, dim=0)
        attended = ops.flash_attention_score(
            q, k, v, self.heads, real_shift=self.cached_bias_f16, attn_mask=mask,
            scalar_value=self.scale, input_layout="BNSD",
        )
        valid = attended[..., : self.head_width].astype(self.compute_dtype)
        out = self.proj(valid.swapaxes(1, 2).reshape(batch_windows, n, channels))
        return out.astype(ms.float32) if self.compute_dtype != ms.float32 else out


class SelectiveCastLinear(nn.Cell):
    """Wrap an nn.Dense or nn.Conv2d with native low-precision weights while keeping residual/norm boundary FP32."""

    def __init__(self, inner: nn.Cell, compute_dtype):
        super().__init__()
        self.inner = inner
        self.compute_dtype = compute_dtype
        _cast_cell_params(self.inner, compute_dtype)

    def construct(self, x):
        return self.inner(x.astype(self.compute_dtype)).astype(ms.float32)


def optimize_drct_model(
    model: DRCTLarge,
    *,
    fused: bool,
    batched_polyphase: bool,
    cache_bias: bool,
    compute_dtype=ms.float32,
) -> DRCTLarge:
    """Apply deployment optimizations in-place on a freshly loaded DRCTLarge model."""
    if batched_polyphase and isinstance(model.upsample, PolyphaseTail):
        model.upsample = BatchedPolyphaseTail(model.upsample)

    for layer in model.layers:
        if compute_dtype != ms.float32:
            if layer.adjust is not None:
                for i in range(len(layer.adjust)):
                    layer.adjust[i] = SelectiveCastLinear(layer.adjust[i], compute_dtype)
            if hasattr(layer, "conv") and layer.conv is not None:
                layer.conv = SelectiveCastLinear(layer.conv, compute_dtype)
        for block in layer.blocks:
            if fused:
                block.attn = (
                    CachedFusedWindowAttention(block.attn, model.indices, compute_dtype)
                    if (cache_bias or compute_dtype != ms.float32)
                    else FusedWindowAttention(block.attn)
                )
            elif cache_bias or compute_dtype != ms.float32:
                block.attn = CachedWindowAttention(block.attn, model.indices, compute_dtype)

            if compute_dtype != ms.float32:
                block.fc1 = SelectiveCastLinear(block.fc1, compute_dtype)
                block.fc2 = SelectiveCastLinear(block.fc2, compute_dtype)
                if block.skip_projection is not None:
                    block.skip_projection = SelectiveCastLinear(block.skip_projection, compute_dtype)
    model.set_train(False)
    return model


def build_arm_models(
    arm_name: str,
    orig_ckpt: Path,
    cand_ckpt: Path,
    cand_kernel: Path,
    groups: int,
    device: str,
):
    """Build (explicit_model, fused_model_or_None) for one deployment configuration."""
    is_orig = arm_name.startswith("original")
    dtype = ms.float32
    if arm_name.endswith("bf16"):
        dtype = ms.bfloat16
    elif arm_name.endswith("fp16"):
        dtype = ms.float16
    fast_opt = ("fast" in arm_name) or (dtype != ms.float32)

    def make_one(fused_flag: bool):
        if is_orig:
            m = DRCTLarge(groups=groups, fold_projections=False)
            if groups == 12:
                load_model(m, orig_ckpt)
            return optimize_drct_model(
                m,
                fused=fused_flag,
                batched_polyphase=False,
                cache_bias=fast_opt,
                compute_dtype=dtype,
            )
        m = DRCTLarge(groups=groups, fold_projections=True)
        if groups == 12:
            load_model(m, cand_ckpt)
            install_polyphase_tail(m, cand_kernel)
        return optimize_drct_model(
            m,
            fused=fused_flag,
            batched_polyphase=fast_opt,
            cache_bias=fast_opt,
            compute_dtype=dtype,
        )

    exp_m = make_one(False)
    fused_m = make_one(True) if (device == "Ascend" and not is_orig) else None
    return exp_m, fused_m


def run_jit_probe(exp_m: DRCTLarge, fused_m: DRCTLarge | None, device: str, area_threshold: int) -> dict:
    """Measure compiled @ms.jit static-shape throughput at 64x64 and 128x128 LR."""
    out = {}
    for side in (64, 128):
        use_f = (device == "Ascend") and (fused_m is not None) and (side * side > area_threshold)
        mdl = fused_m if use_f else exp_m
        x = ms.Tensor(np.zeros((1, 3, side, side), dtype=np.float32))
        masks = prepare_masks((side, side)) if device == "Ascend" else (ms.Tensor(shifted_mask(side, side)), None, None)
        mask = masks[1] if use_f else masks[0]

        @ms.jit
        def step(inp, msk):
            return mdl(inp, msk)

        try:
            # Compile + warmup
            for _ in range(3):
                y = step(x, mask)
                _ = y.asnumpy()
                _sync(device)
            times = []
            for _ in range(10):
                _sync(device)
                t0 = perf_counter()
                y = step(x, mask)
                _sync(device)
                times.append((perf_counter() - t0) * 1000.0)
            out[f"{side}x{side}"] = {"status": "ok", "median_ms": float(median(times)), "times_ms": times}
        except Exception as exc:
            out[f"{side}x{side}"] = {"status": "error", "error": repr(exc)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("ckpt", type=Path)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--area-threshold", type=int, default=16384)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--max-set14", type=int, default=14)
    parser.add_argument("--limit-sizes", type=int, default=None, help="Limit size targets for fast CPU smoke")
    parser.add_argument("--skip-jit", action="store_true")
    args = parser.parse_args()

    ms.set_context(device_target=args.device, mode=ms.PYNATIVE_MODE)
    orig_ckpt = args.prior / "drct-l-ema.ckpt"

    arms = (
        ("original_fp32", "folded_base_fp32", "folded_fast_fp32", "original_bf16", "folded_fast_bf16", "original_fp16", "folded_fast_fp16")
        if args.device == "Ascend"
        else ("original_fp32", "folded_base_fp32", "folded_fast_fp32")
    )

    record = {
        "provenance": {
            "device": args.device,
            "mindspore": ms.__version__,
            "groups": args.groups,
            "area_threshold": args.area_threshold,
            "source_sha256": digest(Path(__file__)),
            "weights": {
                "original": digest(orig_ckpt) if args.groups == 12 else None,
                "candidate_ckpt": digest(args.ckpt) if args.groups == 12 else None,
                "candidate_kernel": digest(args.kernel) if args.groups == 12 else None,
            },
        },
        "arms": {},
    }

    # Preload Set14 and 4 sizing targets once.
    set14_pairs = []
    for i in range(1, args.max_set14 + 1):
        stem = f"img_{i:03}_SRF_4"
        with Image.open(args.data / "Set14/image_SRF_4" / f"{stem}_LR.png") as im:
            low = np.asarray(im.convert("RGB"))
        with Image.open(args.data / "Set14/image_SRF_4" / f"{stem}_HR.png") as im:
            high = im.convert("RGB")
        set14_pairs.append((stem, low, high))

    size_targets = []
    targets_to_run = MEMORY_TARGETS[: args.limit_sizes] if args.limit_sizes is not None else MEMORY_TARGETS
    for ds, stem, label in targets_to_run:
        with Image.open(args.data / ds / "image_SRF_4" / f"{stem}_LR.png") as im:
            low = np.asarray(im.convert("RGB"))
        size_targets.append((f"{ds}/{stem}", label, low))

    mask_cache = {}
    ref_set14_outputs = {}

    def get_masks(padded):
        if padded not in mask_cache:
            mask_cache[padded] = prepare_masks(padded) if args.device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)
        return mask_cache[padded]

    for arm in arms:
        t0 = perf_counter()
        try:
            exp_m, fused_m = build_arm_models(arm, orig_ckpt, args.ckpt, args.kernel, args.groups, args.device)
        except Exception as exc:
            record["arms"][arm] = {"status": "build_error", "error": repr(exc)}
            print(f"ARM_BUILD_ERROR {arm}: {exc}", flush=True)
            save_record(args.output, record)
            continue

        def run_one(low):
            h, w = low.shape[:2]
            padded = tuple(size + (-size) % WINDOW for size in (h, w))
            use_f = (args.device == "Ascend") and (fused_m is not None) and ((padded[0] * padded[1]) > args.area_threshold)
            return fused_infer(fused_m if use_f else exp_m, low, get_masks(padded), fused=use_f)

        try:
            # 1. Set14 full quality & numerical parity.
            s14_scores = {}
            max_u8_vs_base = 0
            for stem, low, high in set14_pairs:
                u8 = run_one(low)
                s14_scores[stem] = list(map(float, metrics(high, Image.fromarray(u8))))
                if arm in ("original_fp32", "folded_base_fp32"):
                    ref_set14_outputs[(arm, stem)] = u8
                else:
                    ref_key = "original_fp32" if arm.startswith("original") else "folded_base_fp32"
                    if (ref_key, stem) in ref_set14_outputs:
                        d = int(np.abs(u8.astype(np.int16) - ref_set14_outputs[(ref_key, stem)].astype(np.int16)).max())
                        max_u8_vs_base = max(max_u8_vs_base, d)
            s14_mean = np.mean(list(s14_scores.values()), axis=0).tolist()

            # 2. 4-size latency & isolated peak HBM (one arm alive at a time!).
            size_stats = {}
            pbytes = _safe_param_bytes(exp_m)
            for key, label, low in size_targets:
                for _ in range(args.warmups):
                    run_one(low)
                _sync(args.device)
                before = _cur_bytes(args.device)
                _reset_peak(args.device)
                times = []
                for _ in range(args.repeats):
                    _sync(args.device)
                    ts = perf_counter()
                    run_one(low)
                    _sync(args.device)
                    times.append((perf_counter() - ts) * 1000.0)
                peak = _peak_bytes(args.device)
                act = max(0, peak - before)
                size_stats[key] = {
                    "label": label,
                    "median_ms": float(median(times)),
                    "times_ms": times,
                    "param_mib": round(pbytes / (1024**2), 2),
                    "activation_delta_mib": round(act / (1024**2), 2),
                    "isolated_peak_mib": round((pbytes + act) / (1024**2), 2),
                }

            # 3. Optional fixed-shape @ms.jit probe.
            jit_res = {} if args.skip_jit else run_jit_probe(exp_m, fused_m, args.device, args.area_threshold)

            record["arms"][arm] = {
                "status": "ok",
                "set14_mean": s14_mean,
                "set14_rows": s14_scores,
                "max_uint8_diff_vs_fp32_ref": max_u8_vs_base,
                "sizes": size_stats,
                "jit_static_shape": jit_res,
            }
            lat_str = " / ".join(f"{size_stats[k]['median_ms']:.1f}ms" for k, _, _ in size_targets)
            last_hbm = size_stats[size_targets[-1][0]]["isolated_peak_mib"]
            print(
                f"PRECISION_ARM {arm:18s}: Set14={s14_mean[0]:.5f}/{s14_mean[1]:.5f} (max_u8={max_u8_vs_base}) | "
                f"lat=[{lat_str}] | HBM_last={last_hbm:.1f}MiB ({perf_counter()-t0:.1f}s)",
                flush=True,
            )
        except Exception as exc:
            record["arms"][arm] = {"status": "runtime_error", "error": repr(exc)}
            print(f"ARM_RUNTIME_ERROR {arm}: {exc}", flush=True)
        finally:
            del exp_m, fused_m
            save_record(args.output, record)

    print("PRECISION_AND_POLYPHASE_PROBE_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
