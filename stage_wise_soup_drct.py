"""Zero-leakage Global vs. Stage-Wise Decoupled Weight Merging (SD-Soup) for Folded DRCT-L.

Evaluates uniform soup, global simplex soup, and 4-stage block-coordinate-ascent SD-Soup
strictly on DIV2K val12, blinds-tests all finalists on DIV2K confirm8, and exports
verified refolded checkpoints + 5x5 polyphase kernels.
"""

import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, WINDOW, reflect_pad_rgb
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fold_upsampler import coefficients
from probe_drct_fused_attention import FusedWindowAttention, infer as fused_infer, prepare_masks
from region_pilot import digest, load_model
from soup_drct_folded import load_candidate_state
from train_div2k import load_pair
from train_drct_folded_stage2 import (
    apply_params,
    check_refold_parity,
    configure_device,
    evaluate_split,
    locate_validation_pairs,
    mean_metrics,
    snapshot_params,
)


def make_fast_val_evaluator(model: DRCTLarge, device: str):
    """Build a fast fused-attention evaluator on Ascend (same parameters, ~27% faster on 2K DIV2K images)."""
    if device != "Ascend":
        return lambda split_pairs: evaluate_split(model, split_pairs)

    fused = DRCTLarge(groups=len(model.layers), fold_projections=True)
    ms.load_param_into_net(fused, model.parameters_dict(), strict_load=True)
    for layer in fused.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    fused.set_train(False)
    mask_cache = {}
    img_cache = {}

    def fast_eval(split_pairs: dict[str, tuple[Path, Path]]) -> dict[str, list[float]]:
        # Sync updated parameters from explicit model into fused view.
        src = {p.name: p for p in model.get_parameters()}
        for p in fused.get_parameters():
            if p.name in src:
                p.set_data(src[p.name].data)
        rows = {}
        from PIL import Image
        for img_id, (lr_p, hr_p) in sorted(split_pairs.items()):
            if img_id not in img_cache:
                low, high = load_pair(lr_p, hr_p)
                img_cache[img_id] = (low, Image.fromarray(high))
            low, gt = img_cache[img_id]
            h, w = low.shape[:2]
            padded = tuple(sz + (-sz) % WINDOW for sz in (h, w))
            if padded not in mask_cache:
                mask_cache[padded] = prepare_masks(padded)
            out_u8 = fused_infer(fused, low, mask_cache[padded], fused=True)
            rows[img_id] = list(map(float, metrics(gt, Image.fromarray(out_u8))))
        return rows

    return fast_eval


STAGES = ("stage_0_shallow", "stage_1_mid_early", "stage_2_mid_late", "stage_3_deep_tail")


def param_stage(name: str) -> str:
    if name.startswith("conv_first."):
        return "stage_0_shallow"
    if name.startswith("layers."):
        g = int(name.split(".")[1])
        if g <= 2:
            return "stage_0_shallow"
        if g <= 5:
            return "stage_1_mid_early"
        if g <= 8:
            return "stage_2_mid_late"
        return "stage_3_deep_tail"
    return "stage_3_deep_tail"


def simplex_points(k: int, denom: int = 4) -> list[tuple[float, ...]]:
    """Generate all k-tuples on the simplex with step 1/denom (including anchor w0 weight)."""
    pts = []
    for comb in itertools.combinations_with_replacement(range(k), denom):
        counts = [0] * k
        for idx in comb:
            counts[idx] += 1
        pts.append(tuple(c / denom for c in counts))
    return sorted(set(pts))


def build_stage_state(
    w0: dict[str, np.ndarray],
    spec_list: list[dict[str, np.ndarray]],
    stage_weights: dict[str, tuple[float, ...]],
    scale_gamma: float = 1.0,
) -> dict[str, np.ndarray]:
    """Build merged parameter dict using per-stage weights (first entry is w0 anchor weight)."""
    out = {}
    for k, base_arr in w0.items():
        st_name = param_stage(k)
        ws = stage_weights[st_name]
        # ws = (a0, a1, ..., aK) summing to 1.0; task-vector form w0 + gamma * sum_{i>=1} a_i (w_i - w0)
        base = base_arr.astype(np.float64)
        delta = np.zeros_like(base)
        for i, sp in enumerate(spec_list):
            wi = float(ws[i + 1])
            if wi != 0.0:
                delta += wi * (sp[k].astype(np.float64) - base)
        out[k] = (base + float(scale_gamma) * delta).astype(np.float32)
    return out


def summarize_rows(cand_rows: dict[str, list[float]], zero_rows: dict[str, list[float]], seed: int) -> dict:
    keys = sorted(zero_rows)
    c = np.array([cand_rows[k] for k in keys], dtype=np.float64)
    z = np.array([zero_rows[k] for k in keys], dtype=np.float64)
    diff = c - z
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    trimmed = float(np.delete(diff[:, 0], int(np.argmax(diff[:, 0]))).mean()) if len(diff) > 1 else float(diff[:, 0].mean())
    return {
        "count": len(keys),
        "zero_mean": z.mean(axis=0).tolist(),
        "cand_mean": c.mean(axis=0).tolist(),
        "delta_mean": diff.mean(axis=0).tolist(),
        "paired_95_ci": ci,
        "psnr_wins": int((diff[:, 0] > 0).sum()),
        "ssim_wins": int((diff[:, 1] > 0).sum()),
        "trimmed_drop_max": trimmed,
    }


def export_verified(model: DRCTLarge, state: dict[str, np.ndarray], export_dir: Path, device: str, val_pairs) -> dict:
    export_dir.mkdir(parents=True, exist_ok=True)
    apply_params(model, state)
    model.set_train(False)
    ckpt_path = export_dir / "soup-folded.ckpt"
    ms.save_checkpoint(model, str(ckpt_path))
    probe_lr, probe_hr = val_pairs["val12"][sorted(val_pairs["val12"])[0]]
    low_rgb, _ = load_pair(probe_lr, probe_hr)
    parity, (weight, bias) = check_refold_parity(model, low_rgb[:64, :64], device)
    kernel_path = export_dir / "soup-upsample-interior.npz"
    np.savez(kernel_path, weight=weight, bias=bias)
    summary = {
        "ckpt": str(ckpt_path),
        "ckpt_sha256": digest(ckpt_path),
        "kernel": str(kernel_path),
        "kernel_sha256": digest(kernel_path),
        "folded_parameters": int(sum(p.size for p in model.trainable_params())),
        "deploy_parameters": int(sum(p.size for p in model.trainable_params()) + weight.size + bias.size),
        "refold_parity": parity,
    }
    save_record(export_dir / "export-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("val_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spec", action="append", required=True, help="name=path_to_npz (pass 2 to 4 specialists)")
    parser.add_argument("--anchor-ckpt", type=Path, default=None, help="Optional anchor folded ckpt (defaults to prior/teacher-folded.ckpt)")
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--denom", type=int, default=4, help="Simplex denominator (4 => step 0.25)")
    parser.add_argument("--sd-rounds", type=int, default=2, help="Coordinate ascent rounds for SD-Soup")
    parser.add_argument("--min-gain-db", type=float, default=5e-5, help="Minimum val12 gain to move a stage weight")
    parser.add_argument("--preset-sd-json", type=str, default=None, help="Optional JSON dict {stage: [w0, w1, ...]} to skip grid search and evaluate/export directly")
    parser.add_argument("--preset-global-weights", type=str, default=None, help="Optional comma weights e.g. 0,0.5,0.25,0.25 for global_soup when using --preset-sd-json")
    parser.add_argument("--preset-gamma", type=float, default=1.20, help="Scaled gamma to test alongside 1.0 in preset mode")
    parser.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args()

    configure_device(args.device)
    manifest = json.loads(args.manifest.read_text())
    val_pairs, missing = locate_validation_pairs(manifest, [args.val_dir])
    if missing["val12"] or missing["confirm8"]:
        raise FileNotFoundError(f"Missing validation pairs: {missing}")

    model = DRCTLarge(groups=args.groups, fold_projections=True)
    anchor_path = args.anchor_ckpt if args.anchor_ckpt is not None else (args.prior / "teacher-folded.ckpt")
    if args.groups == 12:
        load_model(model, anchor_path)
    model.set_train(False)
    w0 = snapshot_params(model)

    spec_names = []
    spec_paths = {}
    spec_list = []
    for item in args.spec:
        name, pstr = item.split("=", 1)
        p = Path(pstr)
        spec_names.append(name)
        spec_paths[name] = p
        spec_list.append(load_candidate_state(p, w0) if args.groups == 12 else {k: v.copy() for k, v in w0.items()})

    k_total = 1 + len(spec_list)  # w0 + K specialists
    grid = simplex_points(k_total, args.denom)
    # Exclude pure w0 for candidate merging (still evaluated as zero anchor)
    cand_grid = [pt for pt in grid if pt[0] < 1.0]

    args.output.mkdir(parents=True, exist_ok=True)
    out_json = args.output / "sd-soup-result.json"

    t0 = perf_counter()
    fast_eval = make_fast_val_evaluator(model, args.device)
    apply_params(model, w0)
    zero_val12 = fast_eval(val_pairs["val12"])
    zero_confirm8 = fast_eval(val_pairs["confirm8"])

    # 1. Global simplex scan on val12 (strictly zero test-set leakage).
    global_evals = {}
    best_global_pt = None
    best_global_key = None
    best_global_score = -1e9
    best_global_summary = None

    # Include uniform across all specialists explicitly even if not on 1/denom grid.
    uni_pt = (0.0,) + tuple(1.0 / len(spec_list) for _ in spec_list)
    sd_trace = []
    scale_evals = {}

    if args.preset_sd_json is not None:
        raw_sw = json.loads(args.preset_sd_json)
        cur_sw = {s: tuple(float(x) for x in raw_sw[s]) for s in STAGES}
        best_global_pt = (
            tuple(float(x) for x in args.preset_global_weights.split(","))
            if args.preset_global_weights
            else uni_pt
        )
        best_global_key = "_".join(f"{v:.3f}" for v in best_global_pt)
        best_gamma = float(args.preset_gamma)
    else:
        # Focus global scan on a0 <= 0.25 (anchor weight <= 0.25) plus pure specialists so K=4 stays fast (~25 pts).
        scan_pts = list(dict.fromkeys([uni_pt, *[pt for pt in cand_grid if pt[0] <= 0.25]]))

        for pt in scan_pts:
            key = "_".join(f"{v:.3f}" for v in pt)
            sw = {s: pt for s in STAGES}
            st = build_stage_state(w0, spec_list, sw, 1.0)
            apply_params(model, st)
            rows = fast_eval(val_pairs["val12"])
            summ = summarize_rows(rows, zero_val12, args.seed)
            global_evals[key] = {"weights": list(pt), "val12": summ}
            dp, ds = summ["delta_mean"]
            # Prefer positive/non-negative SSIM; fallback to pure PSNR if none satisfies SSIM >= 0.
            score = dp + (10.0 if ds >= -1e-6 else 0.0)
            if score > best_global_score:
                best_global_score = score
                best_global_pt = pt
                best_global_key = key
                best_global_summary = summ
            print(f"GLOBAL {key}: dP={dp:+.6f} dS={ds:+.6e} wins={summ['psnr_wins']}/12", flush=True)

        # 2. Regularized Stage-Wise Coordinate Ascent (SD-Soup) strictly on val12.
        cur_sw = {s: best_global_pt for s in STAGES}
        cur_val12_summ = best_global_summary
        sd_trace = [{"round": 0, "stage": "init_global", "stage_weights": {s: list(w) for s, w in cur_sw.items()}, "val12": cur_val12_summ}]

        # Compact physically meaningful per-stage basis: uniform + pure specialists + anchor-0.5 mixes + pairwise 50/50.
        k_sp = len(spec_list)
        stage_cands = [best_global_pt, uni_pt, (1.0,) + (0.0,) * k_sp]
        for i in range(k_sp):
            v = [0.0] * k_total
            v[i + 1] = 1.0
            stage_cands.append(tuple(v))
        for i in range(k_sp):
            for j in range(i + 1, k_sp):
                v = [0.0] * k_total
                v[i + 1] = 0.5
                v[j + 1] = 0.5
                stage_cands.append(tuple(v))
        for i in range(k_sp):
            v = [0.0] + [0.5 / (k_sp - 1)] * k_sp
            v[i + 1] = 0.5
            stage_cands.append(tuple(v))
        stage_cands = list(dict.fromkeys(stage_cands))

        for rnd in range(1, args.sd_rounds + 1):
            improved_any = False
            for st_name in STAGES:
                best_pt_for_stage = cur_sw[st_name]
                best_summ_for_stage = cur_val12_summ
                for pt in stage_cands:
                    if pt == cur_sw[st_name]:
                        continue
                    trial_sw = {**cur_sw, st_name: pt}
                    st = build_stage_state(w0, spec_list, trial_sw, 1.0)
                    apply_params(model, st)
                    rows = fast_eval(val_pairs["val12"])
                    summ = summarize_rows(rows, zero_val12, args.seed)
                    dp_gain = summ["delta_mean"][0] - best_summ_for_stage["delta_mean"][0]
                    ssim_ok = summ["delta_mean"][1] >= (best_global_summary["delta_mean"][1] - 2e-6)
                    if dp_gain >= args.min_gain_db and ssim_ok:
                        best_pt_for_stage = pt
                        best_summ_for_stage = summ
                if best_pt_for_stage != cur_sw[st_name]:
                    cur_sw[st_name] = best_pt_for_stage
                    cur_val12_summ = best_summ_for_stage
                    improved_any = True
                    print(
                        f"SD_UPDATE r{rnd} {st_name:18s} -> {[round(x,3) for x in best_pt_for_stage]} | "
                        f"val12 dP={cur_val12_summ['delta_mean'][0]:+.6f} dS={cur_val12_summ['delta_mean'][1]:+.6e}",
                        flush=True,
                    )
                    sd_trace.append({
                        "round": rnd,
                        "stage": st_name,
                        "stage_weights": {s: list(w) for s, w in cur_sw.items()},
                        "val12": cur_val12_summ,
                    })
            if not improved_any:
                break

        # 3. Check mild task-vector scaling on SD-Soup strictly on val12.
        best_gamma = 1.0
        best_scaled_summ = cur_val12_summ
        for gamma in (0.90, 1.00, 1.10, 1.15, 1.20):
            st = build_stage_state(w0, spec_list, cur_sw, gamma)
            apply_params(model, st)
            rows = fast_eval(val_pairs["val12"])
            summ = summarize_rows(rows, zero_val12, args.seed)
            scale_evals[f"{gamma:.2f}"] = summ
            print(f"SD_SCALE gamma={gamma:.2f}: val12 dP={summ['delta_mean'][0]:+.6f} dS={summ['delta_mean'][1]:+.6e}", flush=True)
            if (
                summ["delta_mean"][0] >= best_scaled_summ["delta_mean"][0] + args.min_gain_db
                and summ["delta_mean"][1] >= best_global_summary["delta_mean"][1] - 2e-6
            ):
                best_gamma = gamma
                best_scaled_summ = summ

    # 4. Blind confirmation on DIV2K confirm8 for all finalists (exact explicit FP32 parity).
    finalists = {
        "uniform_soup": ({s: uni_pt for s in STAGES}, 1.0),
        "global_soup": ({s: best_global_pt for s in STAGES}, 1.0),
        "sd_soup": (cur_sw, 1.0),
    }
    if best_gamma != 1.0:
        finalists["sd_soup_scaled"] = (cur_sw, best_gamma)

    confirm8_results = {}
    exports = {}
    for fname, (sw, gm) in finalists.items():
        st = build_stage_state(w0, spec_list, sw, gm)
        apply_params(model, st)
        c8_rows = evaluate_split(model, val_pairs["confirm8"])
        v12_rows = evaluate_split(model, val_pairs["val12"])
        confirm8_results[fname] = {
            "stage_weights": {s: list(w) for s, w in sw.items()},
            "scale_gamma": gm,
            "val12": summarize_rows(v12_rows, zero_val12, args.seed),
            "confirm8": summarize_rows(c8_rows, zero_confirm8, args.seed + 1),
        }
        print(
            f"FINALIST {fname:15s}: val12 dP={confirm8_results[fname]['val12']['delta_mean'][0]:+.6f} | "
            f"confirm8 dP={confirm8_results[fname]['confirm8']['delta_mean'][0]:+.6f} "
            f"dS={confirm8_results[fname]['confirm8']['delta_mean'][1]:+.6e} "
            f"({confirm8_results[fname]['confirm8']['psnr_wins']}/8)",
            flush=True,
        )
        if fname in ("global_soup", "sd_soup", "sd_soup_scaled") and args.groups == 12:
            exports[fname] = export_verified(model, st, args.output / f"export-{fname}", args.device, val_pairs)

    record = {
        "provenance": {
            "device": args.device,
            "mindspore": ms.__version__,
            "groups": args.groups,
            "source_sha256": digest(Path(__file__)),
            "specialists": {n: (digest(spec_paths[n]) if args.groups == 12 else None) for n in spec_names},
            "elapsed_seconds": float(perf_counter() - t0),
        },
        "specialist_order": ["w0_anchor", *spec_names],
        "global_winner_key": best_global_key,
        "global_evals": global_evals,
        "sd_trace": sd_trace,
        "scale_evals": scale_evals,
        "finalists": confirm8_results,
        "exports": exports,
    }
    save_record(out_json, record)
    print("SD_SOUP_COMPLETE", digest(out_json), flush=True)


if __name__ == "__main__":
    main()
