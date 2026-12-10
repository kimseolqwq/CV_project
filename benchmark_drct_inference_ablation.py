"""Same-device 5-arm inference ablation for Folded-DRCT-TOD on Ascend 910B4.

Measures interleaved steady-state latency and quality across 4 representative LR sizes
spanning small -> boundary -> medium-large -> large inputs:
  1. original:                  DRCT-L (27.58M, explicit attention)
  2. folded_linear:             + Projection Folding (23.49M, linear upsample, explicit)
  3. folded_polyphase_explicit: + 5x5 Polyphase Tail (23.57M, explicit attention)
  4. folded_polyphase_fused:    + Global FusedWindowAttention (23.57M, always fused)
  5. shape_aware:               + Shape-Aware Dispatch (area_threshold=16384)
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from benchmark_drct_shape_aware_x4 import clone_with_fused_attention
from drct_l import DRCTLarge, WINDOW, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import infer as fused_infer, prepare_masks
from region_pilot import digest, load_model


DEFAULT_TARGETS = (
    ("Set14", "img_006_SRF_4", "small_69x69"),
    ("Set14", "img_003_SRF_4", "boundary_128x128"),
    ("Set14", "img_002_SRF_4", "medlarge_144x180"),
    ("Urban100", "img_020_SRF_4", "large_240x320"),
)

ARMS = (
    "original",
    "folded_linear",
    "folded_polyphase_explicit",
    "folded_polyphase_fused",
    "shape_aware",
)


def _sync(device: str):
    if device == "Ascend":
        ms.runtime.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root data directory containing Set14/ and Urban100/")
    parser.add_argument("prior", type=Path, help="Prior directory containing drct-l-ema.ckpt")
    parser.add_argument("ckpt", type=Path, help="Exported folded checkpoint (e.g. soup-folded.ckpt)")
    parser.add_argument("kernel", type=Path, help="Exported 5x5 polyphase interior kernel (.npz)")
    parser.add_argument("output", type=Path, help="Output JSON path")
    parser.add_argument("--area-threshold", type=int, default=16384)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    args = parser.parse_args()

    orig_ckpt = args.prior / "drct-l-ema.ckpt"
    if args.device == "Ascend":
        ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    else:
        ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)

    targets = []
    for ds, stem, label in DEFAULT_TARGETS:
        lr = args.data / ds / "image_SRF_4" / f"{stem}_LR.png"
        hr = args.data / ds / "image_SRF_4" / f"{stem}_HR.png"
        if not (lr.is_file() and hr.is_file()):
            raise FileNotFoundError(f"Missing target pair: {lr} / {hr}")
        targets.append((ds, stem, label, lr, hr))

    if args.groups == 12:
        original = load_model(DRCTLarge(groups=12), orig_ckpt)
        folded_linear = load_model(DRCTLarge(groups=12, fold_projections=True), args.ckpt)
        folded_poly_exp = install_polyphase_tail(
            load_model(DRCTLarge(groups=12, fold_projections=True), args.ckpt),
            args.kernel,
        )
    else:
        original = DRCTLarge(groups=args.groups)
        folded_linear = DRCTLarge(groups=args.groups, fold_projections=True)
        folded_poly_exp = DRCTLarge(groups=args.groups, fold_projections=True)

    original.set_train(False)
    folded_linear.set_train(False)
    folded_poly_exp.set_train(False)
    folded_poly_fused = clone_with_fused_attention(folded_poly_exp) if args.device == "Ascend" else folded_poly_exp

    params = {
        "original": sum(p.size for p in original.trainable_params()),
        "folded_linear": sum(p.size for p in folded_linear.trainable_params()),
        "folded_polyphase_explicit": sum(p.size for p in folded_poly_exp.trainable_params()),
        "folded_polyphase_fused": sum(p.size for p in folded_poly_fused.trainable_params()),
        "shape_aware": sum(p.size for p in folded_poly_exp.trainable_params()),
    }

    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "area_threshold": args.area_threshold,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "source_sha256": digest(Path(__file__)),
        "weights": {
            "original": digest(orig_ckpt) if args.groups == 12 else None,
            "candidate_ckpt": digest(args.ckpt) if args.groups == 12 else None,
            "candidate_kernel": digest(args.kernel) if args.groups == 12 else None,
        },
        "pairs_sha256": {
            f"{ds}/{stem}": [digest(lr), digest(hr)] for ds, stem, _, lr, hr in targets
        },
        "timing_scope": "same-device interleaved steady-state in-memory RGB to quantized host RGB, cached mask, batch 1",
    }

    record = {"provenance": provenance, "parameters": params, "rows": {}}
    total_iters = args.warmups + args.repeats

    for ds, stem, label, lr_path, hr_path in targets:
        with Image.open(lr_path) as im:
            low = np.asarray(im.convert("RGB"))
        with Image.open(hr_path) as im:
            high = im.convert("RGB")
        h, w = low.shape[:2]
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        padded_area = padded[0] * padded[1]
        use_fused = (args.device == "Ascend") and (padded_area > args.area_threshold)
        masks = prepare_masks(padded) if args.device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)

        def run_arm(arm: str):
            if arm == "original":
                return fused_infer(original, low, masks, fused=False)
            if arm == "folded_linear":
                return fused_infer(folded_linear, low, masks, fused=False)
            if arm == "folded_polyphase_explicit":
                return fused_infer(folded_poly_exp, low, masks, fused=False)
            if arm == "folded_polyphase_fused":
                return fused_infer(folded_poly_fused, low, masks, fused=(args.device == "Ascend"))
            if arm == "shape_aware":
                if use_fused:
                    return fused_infer(folded_poly_fused, low, masks, fused=True)
                return fused_infer(folded_poly_exp, low, masks, fused=False)
            raise ValueError(arm)

        scores = {}
        outputs_u8 = {}
        for arm in ARMS:
            out_u8 = run_arm(arm)
            outputs_u8[arm] = out_u8
            scores[arm] = list(map(float, metrics(high, Image.fromarray(out_u8))))

        timings = {arm: [] for arm in ARMS}
        for rep in range(total_iters):
            order = ARMS if rep % 2 == 0 else ARMS[::-1]
            for arm in order:
                _sync(args.device)
                t0 = perf_counter()
                run_arm(arm)
                _sync(args.device)
                elapsed_ms = (perf_counter() - t0) * 1000.0
                if rep >= args.warmups:
                    timings[arm].append(elapsed_ms)

        med_ms = {arm: float(median(vals)) for arm, vals in timings.items()}
        iqr_ms = {
            arm: float(np.percentile(vals, 75) - np.percentile(vals, 25))
            for arm, vals in timings.items()
        }
        orig_med = med_ms["original"]
        reduction_pct = {arm: float((orig_med - med_ms[arm]) / orig_med * 100.0) for arm in ARMS}
        max_u8_vs_linear = {
            arm: int(np.max(np.abs(outputs_u8[arm].astype(np.int16) - outputs_u8["folded_linear"].astype(np.int16))))
            for arm in ARMS if arm != "original"
        }

        row_key = f"{ds}/{stem}"
        record["rows"][row_key] = {
            "label": label,
            "lr_hw": [h, w],
            "padded_hw": list(padded),
            "padded_area": padded_area,
            "shape_aware_mode": "fused" if use_fused else "explicit",
            "scores": scores,
            "max_uint8_diff_vs_folded_linear": max_u8_vs_linear,
            "times_ms": timings,
            "median_ms": med_ms,
            "iqr_ms": iqr_ms,
            "reduction_vs_original_pct": reduction_pct,
        }
        save_record(args.output, record)
        print(
            f"ABLATION {label:16s} ({h}x{w} -> {padded[0]}x{padded[1]}, mode={'fused' if use_fused else 'explicit'}):",
            {arm: f"{med_ms[arm]:.2f}ms ({-reduction_pct[arm]:+.2f}%)" for arm in ARMS},
            flush=True,
        )

    print("INFERENCE_ABLATION_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
