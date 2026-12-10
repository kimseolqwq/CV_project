"""Audit (1) inference peak HBM & mask-prep overhead, (2) 214-image specialist & 75/25/0 vs 50/25/25 ablation across Set14+BSD100+Urban100, and (3) top-gain showcase SR PNGs."""

import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from benchmark_drct_shape_aware_x4 import clone_with_fused_attention
from drct_l import DRCTLarge, WINDOW, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fold_upsampler import coefficients
from probe_drct_fused_attention import infer as fused_infer, prepare_masks
from region_pilot import digest, load_model
from soup_drct_folded import blend_weights, load_candidate_state
from train_drct_folded_stage2 import apply_params, snapshot_params


MEMORY_TARGETS = (
    ("Set14", "img_006_SRF_4", "small_69x69"),
    ("Set14", "img_003_SRF_4", "boundary_128x128"),
    ("Set14", "img_002_SRF_4", "medlarge_144x180"),
    ("Urban100", "img_020_SRF_4", "large_240x320"),
)

SHOWCASE_IMAGES = (
    ("Set14", "img_008_SRF_4"),
    ("Set14", "img_011_SRF_4"),
    ("BSD100", "img_052_SRF_4"),
    ("Urban100", "img_011_SRF_4"),
    ("Urban100", "img_081_SRF_4"),
    ("Urban100", "img_052_SRF_4"),
)

DATASET_COUNTS = (
    ("Set14", 14),
    ("BSD100", 100),
    ("Urban100", 100),
)

CANDIDATE_BLENDS = (
    ("s1_ymse_ema", (0.0, 0.0, 1.0, 0.0)),
    ("s2_d4_ema", (0.0, 0.0, 0.0, 1.0)),
    ("s3_freq_ema", (0.0, 1.0, 0.0, 0.0)),
    ("soup_val12_argmax_75_25_00", (0.0, 0.0, 0.75, 0.25)),
)


def _sync(device: str):
    if device == "Ascend":
        ms.runtime.synchronize()


def _reset_peak(device: str):
    if device == "Ascend":
        ms.runtime.reset_peak_memory_stats()


def _cur_bytes(device: str) -> int:
    if device == "Ascend" and hasattr(ms.runtime, "memory_allocated"):
        return int(ms.runtime.memory_allocated())
    return 0


def _peak_bytes(device: str) -> int:
    if device == "Ascend":
        return int(ms.runtime.max_memory_allocated())
    return 0


def _peak_reserved_bytes(device: str) -> int:
    if device == "Ascend" and hasattr(ms.runtime, "max_memory_reserved"):
        return int(ms.runtime.max_memory_reserved())
    return 0


def _param_bytes(model: ms.nn.Cell) -> int:
    return int(sum(p.asnumpy().nbytes for p in model.get_parameters()))


def build_deployed_pair(state: dict[str, np.ndarray], groups: int, device: str):
    """Refold linear folded state into PolyphaseTail + sibling FusedWindowAttention model."""
    model = DRCTLarge(groups=groups, fold_projections=True)
    apply_params(model, state)
    model.set_train(False)
    weight, bias = coefficients(model)
    with tempfile.TemporaryDirectory() as tmpdir:
        kpath = Path(tmpdir) / "kernel.npz"
        np.savez(kpath, weight=weight, bias=bias)
        install_polyphase_tail(model, kpath)
    model.set_train(False)
    fused = clone_with_fused_attention(model) if device == "Ascend" else model
    return model, fused


def measure_memory_and_mask_prep(
    data_dir: Path,
    original: DRCTLarge,
    winner_exp: DRCTLarge,
    winner_fused: DRCTLarge,
    area_threshold: int,
    device: str,
    limit: int | None = None,
) -> dict:
    rows = {}
    targets = MEMORY_TARGETS[:limit] if limit is not None else MEMORY_TARGETS
    for ds, stem, label in targets:
        lr_path = data_dir / ds / "image_SRF_4" / f"{stem}_LR.png"
        with Image.open(lr_path) as im:
            low = np.asarray(im.convert("RGB"))
        h, w = low.shape[:2]
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        padded_area = padded[0] * padded[1]
        use_fused = (device == "Ascend") and (padded_area > area_threshold)

        # Measure mask preparation time (explicit additive mask vs full prepare_masks).
        mask_times_exp = []
        mask_times_fused = []
        for _ in range(5):
            t0 = perf_counter()
            add = ms.Tensor(shifted_mask(*padded))
            _sync(device)
            mask_times_exp.append((perf_counter() - t0) * 1000.0)

            t0 = perf_counter()
            if device == "Ascend":
                masks = prepare_masks(padded)
            else:
                masks = (add, None, None)
            _sync(device)
            mask_times_fused.append((perf_counter() - t0) * 1000.0)

        arm_specs = (
            ("original", original, lambda: fused_infer(original, low, masks, fused=False)),
            ("folded_polyphase_explicit", winner_exp, lambda: fused_infer(winner_exp, low, masks, fused=False)),
            ("folded_polyphase_fused", winner_fused, lambda: fused_infer(winner_fused, low, masks, fused=(device == "Ascend"))),
            ("shape_aware", winner_fused if use_fused else winner_exp, lambda: fused_infer(winner_fused if use_fused else winner_exp, low, masks, fused=use_fused)),
        )
        peaks = {}
        act_deltas = {}
        iso_peaks = {}
        param_bytes_map = {}
        reserved_peaks = {}
        for arm, mdl, fn in arm_specs:
            # Warmup once so static buffers/caches settle, then isolate dynamic activation peak.
            fn()
            _sync(device)
            before = _cur_bytes(device)
            _reset_peak(device)
            fn()
            _sync(device)
            peak = _peak_bytes(device)
            resv = _peak_reserved_bytes(device)
            pbytes = _param_bytes(mdl)
            act = max(0, peak - before)
            peaks[arm] = peak
            act_deltas[arm] = act
            param_bytes_map[arm] = pbytes
            iso_peaks[arm] = pbytes + act
            reserved_peaks[arm] = resv

        rows[f"{ds}/{stem}"] = {
            "label": label,
            "lr_hw": [h, w],
            "padded_hw": list(padded),
            "padded_area": padded_area,
            "shape_aware_mode": "fused" if use_fused else "explicit",
            "mask_prep_explicit_median_ms": float(median(mask_times_exp)),
            "mask_prep_fused_median_ms": float(median(mask_times_fused)),
            "param_bytes": param_bytes_map,
            "process_peak_allocated_bytes": peaks,
            "activation_delta_bytes": act_deltas,
            "isolated_peak_bytes": iso_peaks,
            "process_peak_reserved_bytes": reserved_peaks,
            "param_mib": {k: round(v / (1024**2), 2) for k, v in param_bytes_map.items()},
            "activation_delta_mib": {k: round(v / (1024**2), 2) for k, v in act_deltas.items()},
            "isolated_peak_mib": {k: round(v / (1024**2), 2) for k, v in iso_peaks.items()},
            "process_peak_allocated_mib": {k: round(v / (1024**2), 2) for k, v in peaks.items()},
        }
        print(
            f"MEM_MASK {label:16s}: mask_exp={rows[f'{ds}/{stem}']['mask_prep_explicit_median_ms']:.2f}ms, "
            f"mask_fused={rows[f'{ds}/{stem}']['mask_prep_fused_median_ms']:.2f}ms, "
            f"iso_MiB={rows[f'{ds}/{stem}']['isolated_peak_mib']}, act_MiB={rows[f'{ds}/{stem}']['activation_delta_mib']}",
            flush=True,
        )
    return rows


def save_showcase_pngs(
    data_dir: Path,
    original: DRCTLarge,
    winner_exp: DRCTLarge,
    winner_fused: DRCTLarge,
    out_dir: Path,
    area_threshold: int,
    device: str,
    limit: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    items = SHOWCASE_IMAGES[:limit] if limit is not None else SHOWCASE_IMAGES
    for ds, stem in items:
        lr_path = data_dir / ds / "image_SRF_4" / f"{stem}_LR.png"
        hr_path = data_dir / ds / "image_SRF_4" / f"{stem}_HR.png"
        with Image.open(lr_path) as im:
            low = np.asarray(im.convert("RGB"))
        with Image.open(hr_path) as im:
            high = im.convert("RGB")
        h, w = low.shape[:2]
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        use_fused = (device == "Ascend") and ((padded[0] * padded[1]) > area_threshold)
        masks = prepare_masks(padded) if device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)

        orig_u8 = fused_infer(original, low, masks, fused=False)
        tod_u8 = fused_infer(winner_fused if use_fused else winner_exp, low, masks, fused=use_fused)
        orig_img = Image.fromarray(orig_u8)
        tod_img = Image.fromarray(tod_u8)
        orig_out = out_dir / f"{ds}_{stem}_orig.png"
        tod_out = out_dir / f"{ds}_{stem}_tod.png"
        orig_img.save(orig_out)
        tod_img.save(tod_out)
        orig_sc = list(map(float, metrics(high, orig_img)))
        tod_sc = list(map(float, metrics(high, tod_img)))
        manifest[f"{ds}/{stem}"] = {
            "orig_score": orig_sc,
            "tod_score": tod_sc,
            "delta_psnr": tod_sc[0] - orig_sc[0],
            "orig_sha256": digest(orig_out),
            "tod_sha256": digest(tod_out),
        }
        print(f"SHOWCASE {ds}/{stem}: dPSNR={tod_sc[0] - orig_sc[0]:+.5f} dB", flush=True)
    return manifest


def bootstrap_summary_pair(cand_rows: dict, ref_rows: dict, seed: int) -> dict:
    keys = sorted(cand_rows)
    c = np.array([cand_rows[k] for k in keys], dtype=np.float64)
    r = np.array([ref_rows[k] for k in keys], dtype=np.float64)
    diff = c - r
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    return {
        "count": len(keys),
        "cand_mean": c.mean(axis=0).tolist(),
        "ref_mean": r.mean(axis=0).tolist(),
        "delta_mean": diff.mean(axis=0).tolist(),
        "paired_95_ci": ci,
        "psnr_win_tie_loss": [
            int((diff[:, 0] > 0).sum()),
            int((diff[:, 0] == 0).sum()),
            int((diff[:, 0] < 0).sum()),
        ],
        "ssim_win_tie_loss": [
            int((diff[:, 1] > 0).sum()),
            int((diff[:, 1] == 0).sum()),
            int((diff[:, 1] < 0).sum()),
        ],
    }


def evaluate_dataset_fast(
    data_dir: Path,
    ds: str,
    count: int,
    exp_model: DRCTLarge,
    fused_model: DRCTLarge,
    area_threshold: int,
    device: str,
    mask_cache: dict,
) -> dict[str, list[float]]:
    pairs_dir = data_dir / ds / "image_SRF_4"
    rows = {}
    for number in range(1, count + 1):
        stem = f"img_{number:03}_SRF_4"
        with Image.open(pairs_dir / f"{stem}_LR.png") as im:
            low = np.asarray(im.convert("RGB"))
        with Image.open(pairs_dir / f"{stem}_HR.png") as im:
            high = im.convert("RGB")
        h, w = low.shape[:2]
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        use_fused = (device == "Ascend") and ((padded[0] * padded[1]) > area_threshold)
        if padded not in mask_cache:
            mask_cache[padded] = prepare_masks(padded) if device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)
        out_u8 = fused_infer(fused_model if use_fused else exp_model, low, mask_cache[padded], fused=use_fused)
        rows[stem] = list(map(float, metrics(high, Image.fromarray(out_u8))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("s1_ema", type=Path)
    parser.add_argument("s2_ema", type=Path)
    parser.add_argument("s3_ema", type=Path)
    parser.add_argument("winner_ckpt", type=Path)
    parser.add_argument("winner_kernel", type=Path)
    parser.add_argument("eval_dir", type=Path, help="Directory with existing Set14/BSD100/Urban100_shape_aware.json")
    parser.add_argument("output", type=Path, help="Output JSON path")
    parser.add_argument("--showcase-dir", type=Path, default=None)
    parser.add_argument("--area-threshold", type=int, default=16384)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=100, help="Limit per dataset for CPU smoke")
    parser.add_argument("--limit-aux", type=int, default=None, help="Limit memory/showcase targets for fast CPU smoke")
    args = parser.parse_args()

    if args.device == "Ascend":
        ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    else:
        ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)

    orig_ckpt = args.prior / "drct-l-ema.ckpt"
    if args.groups == 12:
        original = load_model(DRCTLarge(groups=12), orig_ckpt)
        winner_exp = install_polyphase_tail(
            load_model(DRCTLarge(groups=12, fold_projections=True), args.winner_ckpt),
            args.winner_kernel,
        )
    else:
        original = DRCTLarge(groups=args.groups)
        winner_exp = DRCTLarge(groups=args.groups, fold_projections=True)

    original.set_train(False)
    winner_exp.set_train(False)
    winner_fused = clone_with_fused_attention(winner_exp) if args.device == "Ascend" else winner_exp

    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "area_threshold": args.area_threshold,
        "source_sha256": digest(Path(__file__)),
        "weights": {
            "original": digest(orig_ckpt) if args.groups == 12 else None,
            "s1_ema": digest(args.s1_ema) if args.groups == 12 else None,
            "s2_ema": digest(args.s2_ema) if args.groups == 12 else None,
            "s3_ema": digest(args.s3_ema) if args.groups == 12 else None,
            "winner_ckpt": digest(args.winner_ckpt) if args.groups == 12 else None,
            "winner_kernel": digest(args.winner_kernel) if args.groups == 12 else None,
        },
    }

    record = {
        "provenance": provenance,
        "memory_and_mask_prep": {},
        "showcase": {},
        "all214_rows": {"Set14": {}, "BSD100": {}, "Urban100": {}},
        "all214_summary": {},
    }

    # Part A: Peak HBM & mask-prep overhead (before loading base_folded).
    record["memory_and_mask_prep"] = measure_memory_and_mask_prep(
        args.data, original, winner_exp, winner_fused, args.area_threshold, args.device, limit=args.limit_aux
    )
    save_record(args.output, record)

    # Part C: Top-gain showcase SR PNGs (fast, before freeing original/winner).
    if args.showcase_dir is not None:
        record["showcase"] = save_showcase_pngs(
            args.data, original, winner_exp, winner_fused, args.showcase_dir, args.area_threshold, args.device, limit=args.limit_aux
        )
        save_record(args.output, record)

    del original, winner_exp, winner_fused

    # Part B: 214-image specialist & val12-argmax ablation across Set14 + BSD100 + Urban100.
    if args.groups == 12:
        base_folded = load_model(DRCTLarge(groups=12, fold_projections=True), args.prior / "teacher-folded.ckpt")
    else:
        base_folded = DRCTLarge(groups=args.groups, fold_projections=True)
    w0 = snapshot_params(base_folded)
    del base_folded
    if args.groups == 12:
        w_s1 = load_candidate_state(args.s1_ema, w0)
        w_s2 = load_candidate_state(args.s2_ema, w0)
        w_s3 = load_candidate_state(args.s3_ema, w0)
    else:
        w_s1, w_s2, w_s3 = w0, w0, w0

    # Load existing locked original & Folded-DRCT-TOD (EMA 50/25/25) scores from eval_dir when full counts are evaluated.
    for ds, full_n in DATASET_COUNTS:
        existing_path = args.eval_dir / f"{ds}_shape_aware.json"
        if existing_path.is_file() and args.max_images >= full_n:
            ex = json.loads(existing_path.read_text())
            record["all214_rows"][ds]["original"] = {k: v["scores"]["original"] for k, v in ex["rows"].items()}
            record["all214_rows"][ds]["soup_50_25_25_ema"] = {k: v["scores"]["shape_aware"] for k, v in ex["rows"].items()}

    mask_cache = {}
    for cand_name, (a0, a_s3, a_s1, a_s2) in CANDIDATE_BLENDS:
        state = blend_weights(w0, w_s3, w_s1, w_s2, a0, a_s3, a_s1, a_s2)
        exp_m, fused_m = build_deployed_pair(state, args.groups, args.device)
        for ds, full_n in DATASET_COUNTS:
            n_eval = min(full_n, args.max_images)
            t0 = perf_counter()
            rows = evaluate_dataset_fast(
                args.data, ds, n_eval, exp_m, fused_m, args.area_threshold, args.device, mask_cache
            )
            record["all214_rows"][ds][cand_name] = rows
            save_record(args.output, record)
            mean_val = np.mean(list(rows.values()), axis=0).tolist()
            print(f"SPEC_ABL {ds:8s} {cand_name:26s}: {mean_val[0]:.6f} / {mean_val[1]:.6f} ({perf_counter()-t0:.1f}s)", flush=True)
        del exp_m, fused_m

    # Compute paired summaries vs original AND soup_50_25_25_ema vs each other arm.
    for ds, _ in DATASET_COUNTS:
        ds_rows = record["all214_rows"][ds]
        if "original" in ds_rows and "soup_50_25_25_ema" in ds_rows:
            vs_orig = {}
            tod_vs_arm = {}
            for arm_name, rows in ds_rows.items():
                if arm_name != "original":
                    vs_orig[arm_name] = bootstrap_summary_pair(rows, ds_rows["original"], 20261210)
                if arm_name != "soup_50_25_25_ema":
                    tod_vs_arm[arm_name] = bootstrap_summary_pair(ds_rows["soup_50_25_25_ema"], rows, 20261211)
            record["all214_summary"][ds] = {
                "vs_original": vs_orig,
                "tod_50_25_25_vs_arm": tod_vs_arm,
            }

    # Combined BLIND_200 (BSD100+Urban100) and ALL_214 (Set14+BSD100+Urban100) summaries.
    for group_name, ds_list, seed_base in (
        ("BLIND_200", ("BSD100", "Urban100"), 20261212),
        ("ALL_214", ("Set14", "BSD100", "Urban100"), 20261214),
    ):
        if all("original" in record["all214_rows"][ds] for ds in ds_list):
            comb = {}
            for arm_name in record["all214_rows"][ds_list[0]]:
                merged = {}
                for ds in ds_list:
                    for k, v in record["all214_rows"][ds][arm_name].items():
                        merged[f"{ds}/{k}"] = v
                comb[arm_name] = merged
            record["all214_summary"][group_name] = {
                "vs_original": {
                    arm: bootstrap_summary_pair(rows, comb["original"], seed_base)
                    for arm, rows in comb.items() if arm != "original"
                },
                "tod_50_25_25_vs_arm": {
                    arm: bootstrap_summary_pair(comb["soup_50_25_25_ema"], rows, seed_base + 1)
                    for arm, rows in comb.items() if arm != "soup_50_25_25_ema"
                },
            }

    save_record(args.output, record)
    print("SPECIALIST_AND_MEMORY_AUDIT_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
