"""Resumable 3-way or 4-way weight-space Model Soup for Folded DRCT-L (w0, HAT-KD, Pure Y-MSE, optional D4-SED)."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge
from pilot_drct_head import save_record
from region_pilot import digest
from train_div2k import load_pair
from train_drct_folded_stage2 import (
    DEPLOY_PARAMS_12G,
    FOLDED_TRAIN_PARAMS_12G,
    apply_params,
    bootstrap_summary,
    check_refold_parity,
    configure_device,
    create_model,
    evaluate_split,
    locate_validation_pairs,
    mean_metrics,
    save_arrays,
    snapshot_params,
    verify_prior_assets,
)


GRID_STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)


def simplex_grid(include_d4: bool = False) -> list[tuple[str, float, float, float, float]]:
    """Return the pre-registered 15-point (3-way) or 35-point (4-way) simplex grid over (w0, kd, ymse, d4)."""
    points = []
    d4_steps = GRID_STEPS if include_d4 else (0.0,)
    for a_kd in GRID_STEPS:
        for a_ymse in GRID_STEPS:
            for a_d4 in d4_steps:
                if a_kd + a_ymse + a_d4 > 1.0 + 1e-9:
                    continue
                a_0 = max(0.0, round(1.0 - a_kd - a_ymse - a_d4, 6))
                if include_d4:
                    key = f"kd{a_kd:.2f}_ymse{a_ymse:.2f}_d4{a_d4:.2f}"
                else:
                    key = f"kd{a_kd:.2f}_ymse{a_ymse:.2f}"
                points.append((key, float(a_0), float(a_kd), float(a_ymse), float(a_d4)))
    return points


def load_candidate_state(path: Path, template: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Load an .npz state dict and verify exact keys and shapes match template."""
    with np.load(path, allow_pickle=False) as archive:
        missing = [k for k in template if k not in archive.files]
        if missing:
            raise ValueError(f"Missing keys in {path}: {missing[:5]}")
        state = {}
        for k, ref in template.items():
            arr = archive[k].copy()
            if arr.shape != ref.shape:
                raise ValueError(f"Shape mismatch for {k} in {path}: {arr.shape} != {ref.shape}")
            state[k] = arr
    return state


def blend_weights(
    w0: dict[str, np.ndarray],
    w_kd: dict[str, np.ndarray],
    w_ymse: dict[str, np.ndarray],
    w_d4: dict[str, np.ndarray] | None,
    a0: float,
    a_kd: float,
    a_ymse: float,
    a_d4: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute convex linear combination a0*w0 + a_kd*w_kd + a_ymse*w_ymse + a_d4*w_d4."""
    if a_kd == 0.0 and a_ymse == 0.0 and a_d4 == 0.0:
        return {k: v.copy() for k, v in w0.items()}
    if a_d4 != 0.0 and w_d4 is None:
        raise ValueError("Nonzero a_d4 requires w_d4 state")
    out = {}
    for k in w0:
        acc = (
            a0 * w0[k].astype(np.float64)
            + a_kd * w_kd[k].astype(np.float64)
            + a_ymse * w_ymse[k].astype(np.float64)
        )
        if a_d4 != 0.0 and w_d4 is not None:
            acc = acc + a_d4 * w_d4[k].astype(np.float64)
        out[k] = acc.astype(w0[k].dtype)
    return out


def select_best_soup(
    val12_summaries: dict[str, dict],
    grid: list[tuple[str, float, float, float, float]],
) -> tuple[str, bool]:
    """Select the single best non-zero simplex point on val12 ONLY."""
    weights_by_key = {key: (a_kd, a_ymse, a_d4) for key, _, a_kd, a_ymse, a_d4 in grid}
    non_zero = [key for key, _, a_kd, a_ymse, a_d4 in grid if (a_kd > 0.0 or a_ymse > 0.0 or a_d4 > 0.0)]
    eligible = [key for key in non_zero if val12_summaries[key]["delta_mean"][1] >= 0.0]
    if eligible:
        selected = max(
            eligible,
            key=lambda key: (
                val12_summaries[key]["delta_mean"][0],
                -sum(weights_by_key[key]),
            ),
        )
        return selected, True
    selected = max(
        non_zero,
        key=lambda key: (
            val12_summaries[key]["delta_mean"][0],
            val12_summaries[key]["delta_mean"][1],
        ),
    )
    return selected, False


def export_soup_candidate(
    model: DRCTLarge,
    blended_state: dict[str, np.ndarray],
    selected_key: str,
    selected_weights: tuple[float, float, float, float],
    crop_lr: np.ndarray,
    output_dir: Path,
    groups: int,
    device: str,
    context: dict,
    include_d4: bool = False,
) -> dict:
    """Export selected soup weights to ckpt + 5x5 polyphase interior kernel with refold parity check."""
    apply_params(model, blended_state)
    export_dir = output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = export_dir / "soup-folded.ckpt"
    kernel_path = export_dir / "soup-upsample-interior.npz"
    ms.save_checkpoint(model, str(ckpt_path))
    train_param_count = sum(p.size for p in model.get_parameters())
    if groups == 12 and train_param_count != FOLDED_TRAIN_PARAMS_12G:
        raise ValueError(f"Unexpected exported folded checkpoint param count: {train_param_count}")

    parity, (weight, bias) = check_refold_parity(model, crop_lr, device)
    if groups == 12 and parity["deploy_parameters"] != DEPLOY_PARAMS_12G:
        raise ValueError(f"Unexpected refolded deploy param count: {parity['deploy_parameters']}")
    save_arrays(kernel_path, weight=weight, bias=bias)

    weight_dict = {
        "a0": selected_weights[0],
        "a_kd": selected_weights[1],
        "a_ymse": selected_weights[2],
    }
    if include_d4:
        weight_dict["a_d4"] = selected_weights[3]

    summary = {
        "context": context,
        "selected_key": selected_key,
        "weights": weight_dict,
        "folded_parameters": train_param_count,
        "deploy_parameters": parity["deploy_parameters"],
        "ckpt_sha256": digest(ckpt_path),
        "kernel_sha256": digest(kernel_path),
        "refold_parity": parity,
    }
    summary_path = export_dir / "export-summary.json"
    save_record(summary_path, summary)
    print("SOUP_EXPORT_COMPLETE", digest(summary_path), flush=True)
    return summary


def run_soup(
    model: DRCTLarge,
    w0: dict[str, np.ndarray],
    w_kd: dict[str, np.ndarray],
    w_ymse: dict[str, np.ndarray],
    w_d4: dict[str, np.ndarray] | None,
    grid: list[tuple[str, float, float, float, float]],
    val12_pairs: dict[str, tuple[Path, Path]],
    confirm8_pairs: dict[str, tuple[Path, Path]],
    val12_ids: list[str],
    confirm8_ids: list[str],
    output_dir: Path,
    groups: int,
    device: str,
    seed: int,
    context: dict,
) -> tuple[dict, dict]:
    """Evaluate resumable simplex grid on val12, confirm once on confirm8, and export."""
    include_d4 = w_d4 is not None
    out_path = output_dir / "soup-result.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        record = json.loads(out_path.read_text())
        if record.get("context") != context:
            raise ValueError("Existing soup-result.json belongs to another provenance/context")
    else:
        record = {"context": context, "val12": {}, "confirm8": {}}

    zero_key = "kd0.00_ymse0.00_d40.00" if include_d4 else "kd0.00_ymse0.00"
    if zero_key not in record["val12"]:
        apply_params(model, w0)
        record["val12"][zero_key] = evaluate_split(model, val12_pairs)
        save_record(out_path, record)
        print("SOUP_VAL12", zero_key, mean_metrics(record["val12"][zero_key]), "delta=[0.0, 0.0]", flush=True)

    zero_rows = record["val12"][zero_key]
    zero_mean = mean_metrics(zero_rows)

    for key, a0, a_kd, a_ymse, a_d4 in grid:
        if key in record["val12"]:
            continue
        state = blend_weights(w0, w_kd, w_ymse, w_d4, a0, a_kd, a_ymse, a_d4)
        apply_params(model, state)
        rows = evaluate_split(model, val12_pairs)
        record["val12"][key] = rows
        save_record(out_path, record)
        cand_mean = mean_metrics(rows)
        delta = [cand_mean[0] - zero_mean[0], cand_mean[1] - zero_mean[1]]
        print("SOUP_VAL12", key, cand_mean, f"delta={delta}", flush=True)

    val12_min_wins = 8 if len(val12_ids) >= 12 else max(1, (len(val12_ids) + 1) // 2)
    confirm8_min_wins = 5 if len(confirm8_ids) >= 8 else max(1, (len(confirm8_ids) + 1) // 2)
    val12_summaries = {
        key: bootstrap_summary(record["val12"][key], zero_rows, val12_ids, seed, min_wins=val12_min_wins)
        for key, _, _, _, _ in grid
    }
    selected_key, ssim_gate = select_best_soup(val12_summaries, grid)
    sel_tuple = next((a0, a_kd, a_ymse, a_d4) for key, a0, a_kd, a_ymse, a_d4 in grid if key == selected_key)

    for key, weights_t in ((zero_key, (1.0, 0.0, 0.0, 0.0)), (selected_key, sel_tuple)):
        if key in record["confirm8"]:
            continue
        state = blend_weights(w0, w_kd, w_ymse, w_d4, *weights_t)
        apply_params(model, state)
        record["confirm8"][key] = evaluate_split(model, confirm8_pairs)
        save_record(out_path, record)
        print("SOUP_CONFIRM8", key, mean_metrics(record["confirm8"][key]), flush=True)

    confirm8_summary = bootstrap_summary(
        record["confirm8"][selected_key],
        record["confirm8"][zero_key],
        confirm8_ids,
        seed + 1,
        min_wins=confirm8_min_wins,
    )
    overall_pass = bool(val12_summaries[selected_key]["passes_gate"] and confirm8_summary["passes_gate"])
    sel_weights = {"a0": sel_tuple[0], "a_kd": sel_tuple[1], "a_ymse": sel_tuple[2]}
    if include_d4:
        sel_weights["a_d4"] = sel_tuple[3]
    record["selection"] = {
        "selected_key": selected_key,
        "weights": sel_weights,
        "ssim_gate_satisfied_on_val12": ssim_gate,
        "val12_summaries": val12_summaries,
        "confirm8_summary": confirm8_summary,
        "overall_pass": overall_pass,
    }
    save_record(out_path, record)
    print("SOUP_COMPLETE", digest(out_path), json.dumps(record["selection"], ensure_ascii=False), flush=True)

    blended_state = blend_weights(w0, w_kd, w_ymse, w_d4, *sel_tuple)
    first_lr, _ = load_pair(*val12_pairs[val12_ids[0]])
    crop_lr = first_lr[:64, :64]
    export_summary = export_soup_candidate(
        model,
        blended_state,
        selected_key,
        sel_tuple,
        crop_lr,
        output_dir,
        groups,
        device,
        context,
        include_d4=include_d4,
    )
    return record, export_summary


def write_crop_pair(lr_path: Path, hr_path: Path, out_dir: Path, img_id: str, lr_side: int = 64) -> tuple[Path, Path]:
    from PIL import Image

    low, high = load_pair(lr_path, hr_path)
    lr_crop = low[:lr_side, :lr_side]
    hr_crop = high[: 4 * lr_side, : 4 * lr_side]
    out_dir.mkdir(parents=True, exist_ok=True)
    lr_out = out_dir / f"{img_id}_lr.png"
    hr_out = out_dir / f"{img_id}_hr.png"
    Image.fromarray(lr_crop).save(lr_out)
    Image.fromarray(hr_crop).save(hr_out)
    return lr_out, hr_out


def run_smoke(args, manifest, val_pairs, sources):
    smoke_dir = args.output / "smoke"
    crop_dir = smoke_dir / "crops"
    val12_ids = manifest["val12_ids"][:2]
    confirm8_ids = manifest["confirm8_ids"][:2]
    val12_crops = {k: write_crop_pair(*val_pairs["val12"][k], crop_dir, f"val_{k}") for k in val12_ids}
    confirm8_crops = {k: write_crop_pair(*val_pairs["confirm8"][k], crop_dir, f"conf_{k}") for k in confirm8_ids}

    model = create_model(args.prior, args.groups)
    w0 = snapshot_params(model)
    rng = np.random.default_rng(args.seed)
    w_kd = {
        k: (v + rng.normal(0.0, 1e-4, v.shape)).astype(v.dtype) if "conv_last" in k else v.copy()
        for k, v in w0.items()
    }
    w_ymse = {
        k: (v + rng.normal(0.0, 1e-4, v.shape)).astype(v.dtype) if "conv_last" in k else v.copy()
        for k, v in w0.items()
    }
    w_d4 = {
        k: (v + rng.normal(0.0, 1e-4, v.shape)).astype(v.dtype) if "conv_last" in k else v.copy()
        for k, v in w0.items()
    }
    kd_path = smoke_dir / "kd-synth.npz"
    ymse_path = smoke_dir / "ymse-synth.npz"
    d4_path = smoke_dir / "d4-synth.npz"
    save_arrays(kd_path, **w_kd)
    save_arrays(ymse_path, **w_ymse)
    save_arrays(d4_path, **w_d4)

    w_kd_loaded = load_candidate_state(kd_path, w0)
    w_ymse_loaded = load_candidate_state(ymse_path, w0)
    w_d4_loaded = load_candidate_state(d4_path, w0)
    smoke_grid = [
        ("kd0.00_ymse0.00_d40.00", 1.0, 0.0, 0.0, 0.0),
        ("kd0.25_ymse0.50_d40.25", 0.0, 0.25, 0.50, 0.25),
        ("kd0.25_ymse0.25_d40.25", 0.25, 0.25, 0.25, 0.25),
    ]
    context = {
        "mode": "smoke",
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "manifest_sha256": digest(args.manifest),
        "kd_sha256": digest(kd_path),
        "ymse_sha256": digest(ymse_path),
        "d4_sha256": digest(d4_path),
        "sources": sources,
        "grid_keys": [g[0] for g in smoke_grid],
        "seed": args.seed,
    }
    soup_record, export_summary = run_soup(
        model,
        w0,
        w_kd_loaded,
        w_ymse_loaded,
        w_d4_loaded,
        smoke_grid,
        val12_crops,
        confirm8_crops,
        val12_ids,
        confirm8_ids,
        args.output,
        args.groups,
        args.device,
        args.seed,
        context,
    )
    smoke_summary = {
        "mode": "smoke",
        "device": args.device,
        "groups": args.groups,
        "selected_key": soup_record["selection"]["selected_key"],
        "refold_parity": export_summary["refold_parity"],
        "soup_result_sha256": digest(args.output / "soup-result.json"),
        "export_summary_sha256": digest(args.output / "export" / "export-summary.json"),
    }
    smoke_path = smoke_dir / "smoke-summary.json"
    save_record(smoke_path, smoke_summary)
    print("SOUP_SMOKE_COMPLETE", digest(smoke_path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="Prior directory containing teacher-folded.ckpt and kit/")
    parser.add_argument("manifest", type=Path, help="Path to results/drct_stage2_val_manifest.json")
    parser.add_argument("output", type=Path, help="Output directory for soup-result.json and export/")
    parser.add_argument("--kd-npz", type=Path, default=None, help="Candidate 1 (.npz) e.g. Engine 3B best-ema/final-ema")
    parser.add_argument("--ymse-npz", type=Path, default=None, help="Candidate 2 (.npz) e.g. Pure Y-MSE best-ema/final-ema")
    parser.add_argument("--d4-npz", type=Path, default=None, help="Optional Candidate 3 (.npz) e.g. Pure-PSNR D4-SED")
    parser.add_argument("--export-weights", type=str, default=None, help="Export-only convex weights 'a_kd,a_ymse[,a_d4]' (a0=1-sum) directly to output/export/")
    parser.add_argument("--val-dir", action="append", type=Path, required=True, help="Roots containing DIV2K valid pairs")
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic 2-group end-to-end verification")
    args = parser.parse_args()

    if not args.smoke and (args.kd_npz is None or args.ymse_npz is None):
        parser.error("--kd-npz and --ymse-npz are required unless --smoke is set")

    manifest = json.loads(args.manifest.read_text())
    val_pairs, missing = locate_validation_pairs(manifest, args.val_dir)
    if missing["val12"] or missing["confirm8"]:
        parser.error(f"Missing manifest-verified validation pairs: {missing}")

    configure_device(args.device)
    repo = Path(__file__).resolve().parent
    sources = {
        name: digest(repo / name)
        for name in (
            Path(__file__).name,
            "train_drct_folded_stage2.py",
            "drct_l.py",
            "drct_polyphase_tail.py",
            "evaluate_set14.py",
            "probe_drct_fold_upsampler.py",
            "probe_drct_fused_attention.py",
        )
    }

    if args.smoke:
        run_smoke(args, manifest, val_pairs, sources)
        return

    prior_hashes = verify_prior_assets(args.prior, manifest, args.groups)
    include_d4 = args.d4_npz is not None
    model = create_model(args.prior, args.groups)
    w0 = snapshot_params(model)
    w_kd = load_candidate_state(args.kd_npz, w0)
    w_ymse = load_candidate_state(args.ymse_npz, w0)
    w_d4 = load_candidate_state(args.d4_npz, w0) if include_d4 else None

    if args.export_weights is not None:
        parts = [float(x.strip()) for x in args.export_weights.split(",") if x.strip()]
        if len(parts) not in (2, 3):
            parser.error("--export-weights expects 'a_kd,a_ymse' or 'a_kd,a_ymse,a_d4'")
        a_kd, a_ymse = parts[0], parts[1]
        a_d4 = parts[2] if len(parts) == 3 else 0.0
        if a_d4 > 0.0 and not include_d4:
            parser.error("Nonzero a_d4 in --export-weights requires --d4-npz")
        if a_kd < 0.0 or a_ymse < 0.0 or a_d4 < 0.0 or (a_kd + a_ymse + a_d4) > 1.0 + 1e-9:
            parser.error(f"Invalid convex weights: {parts}")
        a0 = max(0.0, round(1.0 - a_kd - a_ymse - a_d4, 6))
        sel_key = f"kd{a_kd:.4g}_ymse{a_ymse:.4g}_d4{a_d4:.4g}" if include_d4 else f"kd{a_kd:.4g}_ymse{a_ymse:.4g}"
        context = {
            "mode": "export_weights",
            "device": args.device,
            "mindspore": ms.__version__,
            "groups": args.groups,
            "manifest_sha256": digest(args.manifest),
            "prior_hashes": prior_hashes,
            "kd_npz": str(args.kd_npz),
            "kd_sha256": digest(args.kd_npz),
            "ymse_npz": str(args.ymse_npz),
            "ymse_sha256": digest(args.ymse_npz),
            "sources": sources,
        }
        if include_d4:
            context["d4_npz"] = str(args.d4_npz)
            context["d4_sha256"] = digest(args.d4_npz)
        blended_state = blend_weights(w0, w_kd, w_ymse, w_d4, a0, a_kd, a_ymse, a_d4)
        first_lr, _ = load_pair(*val_pairs["val12"][manifest["val12_ids"][0]])
        export_soup_candidate(
            model,
            blended_state,
            sel_key,
            (a0, a_kd, a_ymse, a_d4),
            first_lr[:64, :64],
            args.output,
            args.groups,
            args.device,
            context,
            include_d4=include_d4,
        )
        return

    grid = simplex_grid(include_d4=include_d4)
    context = {
        "mode": "full",
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "manifest_sha256": digest(args.manifest),
        "prior_hashes": prior_hashes,
        "kd_npz": str(args.kd_npz),
        "kd_sha256": digest(args.kd_npz),
        "ymse_npz": str(args.ymse_npz),
        "ymse_sha256": digest(args.ymse_npz),
        "sources": sources,
        "grid_keys": [g[0] for g in grid],
        "seed": args.seed,
    }
    if include_d4:
        context["d4_npz"] = str(args.d4_npz)
        context["d4_sha256"] = digest(args.d4_npz)

    run_soup(
        model,
        w0,
        w_kd,
        w_ymse,
        w_d4,
        grid,
        val_pairs["val12"],
        val_pairs["confirm8"],
        manifest["val12_ids"],
        manifest["confirm8_ids"],
        args.output,
        args.groups,
        args.device,
        args.seed,
        context,
    )


if __name__ == "__main__":
    main()
