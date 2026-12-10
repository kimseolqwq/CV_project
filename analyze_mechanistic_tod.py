"""Mechanistic CCF-A analysis of Folded-DRCT-TOD:
1. Layer-wise & module-type weight-update orthogonality (cosine similarity & L2 norm ratios).
2. 1D Linear Mode Connectivity (LMC) & PSNR loss barriers on DIV2K val12, plus task-vector scaling.
3. 8-Band Radial 2D FFT error spectrum & 4-orientation directional edge anisotropy on Set14 + Urban100.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from audit_specialists_and_memory import build_deployed_pair
from drct_l import DRCTLarge, WINDOW, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import infer as fused_infer, prepare_masks
from region_pilot import digest, load_model
from soup_drct_folded import load_candidate_state
from train_drct_folded_stage2 import (
    BT601_OFFSET,
    BT601_WEIGHTS,
    apply_params,
    evaluate_split,
    locate_validation_pairs,
    mean_metrics,
    snapshot_params,
)


def classify_module(name: str) -> str:
    if ".attn.qkv" in name:
        return "attn_qkv"
    if ".attn.proj" in name:
        return "attn_proj"
    if ".relative_position_bias_table" in name:
        return "attn_rel_bias"
    if ".fc1" in name:
        return "mlp_fc1"
    if ".fc2" in name:
        return "mlp_fc2"
    if ".skip_projection" in name:
        return "folded_skip_proj"
    if ".norm" in name or name.startswith("norm."):
        return "layernorm"
    if name.startswith("layers.") and ".conv" in name:
        return "group_conv"
    if name.startswith(("conv_first", "conv_after_body")):
        return "stem_body_conv"
    if name.startswith(("conv_before_upsample", "upsample", "conv_last")):
        return "upsample_tail"
    return "other"


def classify_group(name: str) -> str:
    if name.startswith("layers."):
        idx = name.split(".")[1]
        return f"group_{int(idx):02d}"
    if name.startswith("conv_first"):
        return "stem"
    return "tail"


def compute_orthogonality(w0: dict[str, np.ndarray], states: dict[str, dict[str, np.ndarray]]) -> dict:
    keys = sorted(w0)
    names = list(states.keys())
    deltas = {n: {k: (states[n][k].astype(np.float64) - w0[k].astype(np.float64)) for k in keys} for n in names}

    def pair_stats(key_subset: list[str]) -> dict:
        vecs = {
            n: np.concatenate([deltas[n][k].ravel() for k in key_subset])
            for n in names
        }
        norms = {n: float(np.linalg.norm(vecs[n])) for n in names}
        cos = {}
        for i, a in enumerate(names):
            cos[a] = {}
            for j, b in enumerate(names):
                denom = norms[a] * norms[b]
                cos[a][b] = float(np.dot(vecs[a], vecs[b]) / denom) if denom > 1e-18 else 0.0
        return {"l2_norm": norms, "cosine_matrix": cos, "param_count": int(sum(w0[k].size for k in key_subset))}

    by_module = {}
    for mod in sorted({classify_module(k) for k in keys}):
        sub = [k for k in keys if classify_module(k) == mod]
        by_module[mod] = pair_stats(sub)

    by_group = {}
    for grp in sorted({classify_group(k) for k in keys}):
        sub = [k for k in keys if classify_group(k) == grp]
        by_group[grp] = pair_stats(sub)

    return {
        "specialists": names,
        "global": pair_stats(keys),
        "by_module": by_module,
        "by_group": by_group,
    }


def blend_dict(w0: dict[str, np.ndarray], weighted_states: list[tuple[float, dict[str, np.ndarray]]]) -> dict[str, np.ndarray]:
    """Combine anchor w0 with task vectors: w0 + sum(alpha_i * (w_i - w0))."""
    out = {}
    for k in w0:
        base = w0[k].astype(np.float64)
        acc = base.copy()
        for alpha, st in weighted_states:
            if alpha != 0.0:
                acc += float(alpha) * (st[k].astype(np.float64) - base)
        out[k] = acc.astype(np.float32)
    return out


def rgb_u8_to_y(arr: np.ndarray) -> np.ndarray:
    a = arr[4:-4, 4:-4].astype(np.float64) / 255.0
    return (BT601_OFFSET + a @ BT601_WEIGHTS.astype(np.float64)) * 255.0


def radial_fft_and_directional_error(sr_u8: np.ndarray, hr_u8: np.ndarray, n_bins: int = 8) -> dict:
    """Compute 8-band radial 2D FFT squared-error spectrum and 4-orientation directional edge error."""
    ys = rgb_u8_to_y(sr_u8)
    yh = rgb_u8_to_y(hr_u8)
    err = ys - yh
    h, w = err.shape

    # 1. Radially binned 2D FFT power spectrum of error (normalized by total pixel count).
    f_err = np.fft.fftshift(np.fft.fft2(err))
    psd = (np.abs(f_err) ** 2) / float(h * w)
    fy = np.fft.fftshift(np.fft.fftfreq(h)) * 2.0  # [-1, 1] Nyquist units
    fx = np.fft.fftshift(np.fft.fftfreq(w)) * 2.0
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    radial_mse = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (rr >= lo) & (rr <= hi if i == n_bins - 1 else rr < hi)
        radial_mse.append(float(psd[m].mean()) if np.any(m) else 0.0)

    # 2. Four-orientation first-order finite-difference MSE (0 deg H, 90 deg V, 45 deg D1, 135 deg D2).
    dh = float(np.mean((err[:, 1:] - err[:, :-1]) ** 2))
    dv = float(np.mean((err[1:, :] - err[:-1, :]) ** 2))
    dd1 = float(np.mean((err[1:, 1:] - err[:-1, :-1]) ** 2)) * 0.5
    dd2 = float(np.mean((err[1:, :-1] - err[:-1, 1:]) ** 2)) * 0.5
    ori = [dh, dv, dd1, dd2]
    anisotropy = float(np.std(ori) / max(np.mean(ori), 1e-12))
    return {
        "y_mse": float(np.mean(err ** 2)),
        "radial_fft_8band": radial_mse,
        "directional_mse_hv_d1d2": ori,
        "directional_anisotropy": anisotropy,
    }


def evaluate_spectra(
    data_dir: Path,
    models: dict[str, tuple[DRCTLarge, DRCTLarge]],
    area_threshold: int,
    device: str,
    urban_stride: int,
    max_set14: int,
) -> dict:
    targets = []
    for i in range(1, max_set14 + 1):
        targets.append(("Set14", f"img_{i:03}_SRF_4"))
    for i in range(1, 101, urban_stride):
        targets.append(("Urban100", f"img_{i:03}_SRF_4"))

    mask_cache = {}
    per_arm = {arm: {"Set14": [], "Urban100": []} for arm in models}
    for ds, stem in targets:
        lr_p = data_dir / ds / "image_SRF_4" / f"{stem}_LR.png"
        hr_p = data_dir / ds / "image_SRF_4" / f"{stem}_HR.png"
        with Image.open(lr_p) as im:
            low = np.asarray(im.convert("RGB"))
        with Image.open(hr_p) as im:
            hr_u8 = np.asarray(im.convert("RGB"))
        h, w = low.shape[:2]
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        use_fused = (device == "Ascend") and ((padded[0] * padded[1]) > area_threshold)
        if padded not in mask_cache:
            mask_cache[padded] = prepare_masks(padded) if device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)
        for arm, (exp_m, fused_m) in models.items():
            use_f = use_fused and (fused_m is not None)
            out_u8 = fused_infer(fused_m if use_f else exp_m, low, mask_cache[padded], fused=use_f)
            st = radial_fft_and_directional_error(out_u8, hr_u8, n_bins=8)
            per_arm[arm][ds].append(st)

    summary = {"target_counts": {"Set14": max_set14, "Urban100": len(range(1, 101, urban_stride))}, "arms": {}}
    for arm, by_ds in per_arm.items():
        summary["arms"][arm] = {}
        for ds in ("Set14", "Urban100", "COMBINED"):
            items = by_ds["Set14"] + by_ds["Urban100"] if ds == "COMBINED" else by_ds[ds]
            if not items:
                continue
            summary["arms"][arm][ds] = {
                "count": len(items),
                "mean_y_mse": float(np.mean([x["y_mse"] for x in items])),
                "mean_radial_fft_8band": np.mean([x["radial_fft_8band"] for x in items], axis=0).tolist(),
                "mean_directional_mse_hv_d1d2": np.mean([x["directional_mse_hv_d1d2"] for x in items], axis=0).tolist(),
                "mean_directional_anisotropy": float(np.mean([x["directional_anisotropy"] for x in items])),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("val_dir", type=Path)
    parser.add_argument("s1_ema", type=Path)
    parser.add_argument("s2_ema", type=Path)
    parser.add_argument("s3_ema", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--s4-ema", type=Path, default=None, help="Optional 4th specialist EMA .npz")
    parser.add_argument("--area-threshold", type=int, default=16384)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--urban-stride", type=int, default=5, help="Evaluate 100/stride Urban100 images for FFT spectrum")
    parser.add_argument("--max-set14", type=int, default=14)
    parser.add_argument("--skip-lmc", action="store_true")
    args = parser.parse_args()

    ms.set_context(device_target=args.device, mode=ms.PYNATIVE_MODE)

    if args.groups == 12:
        base_folded = load_model(DRCTLarge(groups=12, fold_projections=True), args.prior / "teacher-folded.ckpt")
        original = load_model(DRCTLarge(groups=12), args.prior / "drct-l-ema.ckpt")
    else:
        base_folded = DRCTLarge(groups=args.groups, fold_projections=True)
        original = DRCTLarge(groups=args.groups)
    base_folded.set_train(False)
    original.set_train(False)
    w0 = snapshot_params(base_folded)

    if args.groups == 12:
        states = {
            "S1_ymse": load_candidate_state(args.s1_ema, w0),
            "S2_d4sed": load_candidate_state(args.s2_ema, w0),
            "S3_freq_hard": load_candidate_state(args.s3_ema, w0),
        }
        if args.s4_ema is not None:
            states["S4_hat_kd"] = load_candidate_state(args.s4_ema, w0)
    else:
        rng = np.random.default_rng(7)
        states = {
            k: {p: v + rng.normal(0, 1e-4, v.shape).astype(np.float32) for p, v in w0.items()}
            for k in ("S1_ymse", "S2_d4sed", "S3_freq_hard")
        }

    record = {
        "provenance": {
            "device": args.device,
            "mindspore": ms.__version__,
            "groups": args.groups,
            "source_sha256": digest(Path(__file__)),
            "weights": {
                "s1_ema": digest(args.s1_ema) if args.groups == 12 else None,
                "s2_ema": digest(args.s2_ema) if args.groups == 12 else None,
                "s3_ema": digest(args.s3_ema) if args.groups == 12 else None,
                "s4_ema": digest(args.s4_ema) if (args.groups == 12 and args.s4_ema is not None) else None,
            },
        }
    }

    # 1. Weight-space update orthogonality analysis (instant, exact FP64).
    t0 = perf_counter()
    record["orthogonality"] = compute_orthogonality(w0, states)
    g = record["orthogonality"]["global"]
    print("ORTHOGONALITY_GLOBAL_NORMS:", {k: round(v, 5) for k, v in g["l2_norm"].items()}, flush=True)
    for a, row in g["cosine_matrix"].items():
        print(f"ORTHOGONALITY_COS {a:14s}:", {b: round(v, 4) for b, v in row.items()}, flush=True)
    save_record(args.output, record)
    print(f"ORTHOGONALITY_DONE ({perf_counter() - t0:.1f}s)", flush=True)

    # 2. 1D Linear Mode Connectivity (LMC) & Task-Vector Scaling on DIV2K val12.
    if not args.skip_lmc and args.groups == 12:
        manifest = json.loads(args.manifest.read_text())
        val_pairs, missing = locate_validation_pairs(manifest, [args.val_dir])
        if missing["val12"]:
            raise FileNotFoundError(f"Missing val12 pairs: {missing['val12']}")
        val12 = val_pairs["val12"]

        def eval_state_val12(st: dict[str, np.ndarray]) -> list[float]:
            apply_params(base_folded, st)
            base_folded.set_train(False)
            return mean_metrics(evaluate_split(base_folded, val12))

        lmc = {"val12_zero": eval_state_val12(w0), "segments": {}, "task_vector_scaling": {}}
        names = list(states.keys())
        endpoint_cache = {}
        for n in names:
            endpoint_cache[n] = eval_state_val12(states[n])
            print(f"LMC_ENDPOINT {n:14s}: {endpoint_cache[n][0]:.6f} / {endpoint_cache[n][1]:.6f}", flush=True)

        lambdas = (0.0, 0.25, 0.5, 0.75, 1.0)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                pts = {}
                for lam in lambdas:
                    if lam == 0.0:
                        sc = endpoint_cache[a]
                    elif lam == 1.0:
                        sc = endpoint_cache[b]
                    else:
                        st = blend_dict(w0, [(1.0 - lam, states[a]), (lam, states[b])])
                        sc = eval_state_val12(st)
                    pts[f"{lam:.2f}"] = sc
                best_mid = max(pts[k][0] for k in ("0.25", "0.50", "0.75"))
                best_end = max(pts["0.00"][0], pts["1.00"][0])
                lmc["segments"][f"{a}__to__{b}"] = {
                    "points": pts,
                    "best_midpoint_minus_best_endpoint_db": float(best_mid - best_end),
                }
                print(
                    f"LMC_SEG {a} <-> {b}: best_mid - best_end = {best_mid - best_end:+.6f} dB",
                    flush=True,
                )
                save_record(args.output, {**record, "lmc_val12": lmc})

        # Task-vector scaling along 50/25/25 direction (or equal if 4 specialists).
        weights_dir = [(0.50, states["S1_ymse"]), (0.25, states["S2_d4sed"]), (0.25, states["S3_freq_hard"])]
        if "S4_hat_kd" in states:
            weights_dir = [(0.25, states[n]) for n in names]
        for gamma in (0.0, 0.5, 0.75, 1.0, 1.15, 1.25):
            if gamma == 0.0:
                sc = lmc["val12_zero"]
            else:
                st = blend_dict(w0, [(gamma * w, s) for w, s in weights_dir])
                sc = eval_state_val12(st)
            lmc["task_vector_scaling"][f"{gamma:.2f}"] = sc
            print(f"TASK_SCALE gamma={gamma:.2f}: {sc[0]:.6f} (dP={sc[0] - lmc['val12_zero'][0]:+.6f})", flush=True)
        record["lmc_val12"] = lmc
        save_record(args.output, record)

    # 3. Frequency-domain (Radial 2D FFT) & directional anisotropy spectra on Set14 + Urban100.
    t1 = perf_counter()
    soup_state = blend_dict(
        w0,
        [(0.50, states["S1_ymse"]), (0.25, states["S2_d4sed"]), (0.25, states["S3_freq_hard"])]
        if "S4_hat_kd" not in states
        else [(0.25, states[n]) for n in states],
    )
    models = {"original": (original, None)}
    for arm_name, st in [*states.items(), ("TOD_soup", soup_state)]:
        models[arm_name] = build_deployed_pair(st, args.groups, args.device)
    record["frequency_and_directional"] = evaluate_spectra(
        args.data, models, args.area_threshold, args.device, args.urban_stride, args.max_set14
    )
    save_record(args.output, record)
    print(f"MECHANISTIC_TOD_ANALYSIS_COMPLETE ({perf_counter() - t1:.1f}s)", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
