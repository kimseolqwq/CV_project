"""Independent verifier for Stage-2 folded DRCT-L training, WiSE-FT, and refold export records."""

import argparse
import json
from pathlib import Path

import numpy as np

from region_pilot import digest


FOLDED_TRAIN_PARAMS_12G = 23_488_191
DEPLOY_PARAMS_12G = 23_565_039
WISEFT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
WISEFT_PROTOCOL = "original-folded-anchor-v2"
LEGACY_TRAINER_SHA = "115fe6fb80e7c1f0278e2bd1bb97036d996fb5427bfda0c3152a5af98059efd2"


def recompute_bootstrap(cand_rows: dict, zero_rows: dict, ids: list[str], seed: int, min_wins: int) -> dict:
    cand = np.array([cand_rows[k] for k in ids], dtype=np.float64)
    zero = np.array([zero_rows[k] for k in ids], dtype=np.float64)
    if not (np.isfinite(cand).all() and np.isfinite(zero).all()):
        raise ValueError("Nonfinite validation scores")
    diff = cand - zero
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    delta_psnr, delta_ssim = map(float, diff.mean(axis=0))
    wins = int((diff[:, 0] > 0).sum())
    trimmed = float(np.sort(diff[:, 0])[:-1].mean()) if len(diff) > 1 else delta_psnr
    passes = bool(delta_psnr >= 0.02 and wins >= min_wins and delta_ssim >= 0.0 and trimmed >= 0.01)
    return {
        "delta_mean": [delta_psnr, delta_ssim],
        "paired_95_ci": ci,
        "psnr_wins": wins,
        "trimmed_delta_psnr_drop_max": trimmed,
        "passes_gate": passes,
    }


def check_provenance(provenance: dict, repo: Path, manifest: dict, require_ascend: bool):
    manifest_path = repo / "results/drct_stage2_val_manifest.json"
    if provenance["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Manifest SHA-256 mismatch in provenance")
    for name, expected_sha in provenance["sources"].items():
        actual_sha = digest(repo / name)
        if name == "train_drct_folded_stage2.py" and expected_sha == LEGACY_TRAINER_SHA:
            continue
        if actual_sha != expected_sha:
            raise ValueError(f"Source SHA-256 mismatch for {name}: {actual_sha} != {expected_sha}")
    if provenance["groups"] == 12:
        for asset, expected_sha in provenance["prior_hashes"].items():
            if manifest["frozen_assets"][asset] != expected_sha:
                raise ValueError(f"Prior asset mismatch for {asset}")
    if require_ascend and provenance["device"] != "Ascend":
        raise ValueError(f"Expected Ascend device in provenance, got {provenance['device']}")


def verify_smoke(smoke_path: Path, npu_txt: Path | None, require_ascend: bool):
    smoke = json.loads(smoke_path.read_text())
    if require_ascend:
        if smoke["device"] != "Ascend":
            raise ValueError(f"Expected Ascend smoke, got {smoke['device']}")
        if npu_txt is None or not npu_txt.is_file() or "910B4" not in npu_txt.read_text():
            raise ValueError("Missing Ascend 910B4 npu.txt")
    ssim_tol = 1e-4 if smoke["device"] == "Ascend" else 1e-5
    refold_tol = 5e-4 if smoke["device"] == "Ascend" else 1e-5
    resume_tol = 1e-5 if smoke["device"] == "Ascend" else 1e-6
    if smoke["ssim_parity"]["abs_diff"] >= ssim_tol:
        raise ValueError("SSIM parity check failed")
    if abs(smoke["dynamic_lr_check"]["ratio"] - 10.0) > 1e-3:
        raise ValueError("Dynamic LR check failed")
    if not all(smoke["gradient_routing"].values()):
        raise ValueError("Gradient routing missing nonzero groups")
    for key in ("zero_step_refold_parity", "trained_ema_refold_parity"):
        p = smoke[key]
        if p["max_float_abs"] > refold_tol or p["max_uint8_diff"] > 1:
            raise ValueError(f"Refold parity out of bounds for {key}: {p}")
    rp = smoke["resume_parity"]
    if rp["loss_abs_diff"] > resume_tol or rp["max_param_abs_diff"] > resume_tol or rp["max_ema_abs_diff"] > resume_tol:
        raise ValueError(f"Resume parity failed: {rp}")
    return {"smoke_verified": True, "smoke_sha256": digest(smoke_path), "smoke": smoke}


def verify_archive(archive: Path, repo: Path, require_ascend: bool = True, evaluation_dir: Path | None = None) -> dict:
    manifest = json.loads((repo / "results/drct_stage2_val_manifest.json").read_text())
    npu_txt = archive / "npu.txt"
    if require_ascend:
        if not npu_txt.is_file() or "910B4" not in npu_txt.read_text():
            raise ValueError("Missing or non-910B4 npu.txt")

    smoke_path = archive / "smoke/smoke.json"
    train_path = archive / "train/training.json"
    evaluation_dir = evaluation_dir or archive
    wise_path = evaluation_dir / "wiseft/wiseft-result.json"
    export_path = evaluation_dir / "export/export-summary.json"

    if smoke_path.is_file() and not train_path.is_file():
        return verify_smoke(smoke_path, npu_txt, require_ascend)

    if not (train_path.is_file() and wise_path.is_file()):
        raise FileNotFoundError("Archive must contain train/training.json and wiseft/wiseft-result.json (or smoke/smoke.json)")

    train_log = json.loads(train_path.read_text())
    wise = json.loads(wise_path.read_text())
    provenance = train_log["provenance"]
    check_provenance(provenance, repo, manifest, require_ascend)
    if wise["context"]["provenance"] != provenance:
        raise ValueError("WiSE-FT provenance differs from training provenance")
    if (wise["context"].get("evaluation_protocol") != WISEFT_PROTOCOL
            or wise["context"].get("evaluation_source_sha256") != digest(repo / "train_drct_folded_stage2.py")):
        raise ValueError("WiSE-FT scores must use the verified original-folded-anchor protocol")
    candidate_key = "best_ema_sha256" if wise["context"]["candidate_label"].startswith("best-") else "final_ema_sha256"
    if (wise["context"]["candidate_sha256"] != train_log[candidate_key]
            or wise["context"]["final_raw_sha256"] != train_log["final_raw_sha256"]):
        raise ValueError("Evaluation checkpoint hashes differ from training")
    if provenance["groups"] == 12 and train_log["trainable_parameters"] != FOLDED_TRAIN_PARAMS_12G:
        raise ValueError(f"Unexpected trainable_parameters: {train_log['trainable_parameters']}")
    if len(train_log["losses"]) != provenance["steps"] or train_log["completed_steps"] != provenance["steps"]:
        raise ValueError("Training did not complete full scheduled steps")
    if not np.isfinite(train_log["losses"]).all():
        raise ValueError("Nonfinite training losses")

    val12_ids = manifest["val12_ids"]
    confirm8_ids = manifest["confirm8_ids"]
    expected_val_keys = {str(a) for a in WISEFT_ALPHAS} | {"raw"}
    if set(wise["val12"]) != expected_val_keys:
        raise ValueError(f"Unexpected val12 keys: {set(wise['val12'])}")
    for key, rows in wise["val12"].items():
        if set(rows) != set(val12_ids):
            raise ValueError(f"Incomplete val12 rows for {key}")

    seed = int(provenance["seed"])
    val12_zero = wise["val12"]["0.0"]
    sel = wise["selection"]
    alpha = float(sel["selected_alpha"])
    if set(wise["confirm8"]) != {"0.0", str(alpha)}:
        raise ValueError(f"confirm8 keys must be exactly {{'0.0', '{alpha}'}}, got {set(wise['confirm8'])}")
    for key, rows in wise["confirm8"].items():
        if set(rows) != set(confirm8_ids):
            raise ValueError(f"Incomplete confirm8 rows for {key}")

    recomputed_val12 = {
        key: recompute_bootstrap(wise["val12"][key], val12_zero, val12_ids, seed, min_wins=8)
        for key in expected_val_keys
    }
    eligible = [(a, recomputed_val12[str(a)]) for a in WISEFT_ALPHAS if a > 0.0 and recomputed_val12[str(a)]["delta_mean"][1] >= 0.0]
    if eligible:
        expected_alpha = max(eligible, key=lambda item: (item[1]["delta_mean"][0], -item[0]))[0]
        expected_ssim_gate = True
    else:
        non_zero = [(a, recomputed_val12[str(a)]) for a in WISEFT_ALPHAS if a > 0.0]
        expected_alpha = max(non_zero, key=lambda item: (item[1]["delta_mean"][0], -item[0]))[0]
        expected_ssim_gate = False

    if alpha != expected_alpha or bool(sel["ssim_gate_satisfied_on_val12"]) != expected_ssim_gate:
        raise ValueError(f"Selected alpha mismatch: recorded {alpha} vs recomputed {expected_alpha}")

    for key, rec in recomputed_val12.items():
        recorded = sel["val12_summaries"][key]
        if rec["psnr_wins"] != recorded["psnr_wins"] or rec["passes_gate"] != recorded["passes_gate"]:
            raise ValueError(f"val12 summary mismatch for {key}")
        np.testing.assert_allclose(rec["delta_mean"], recorded["delta_mean"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(rec["paired_95_ci"], recorded["paired_95_ci"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(rec["trimmed_delta_psnr_drop_max"], recorded["trimmed_delta_psnr_drop_max"], atol=1e-12, rtol=0)

    recomputed_confirm8 = recompute_bootstrap(
        wise["confirm8"][str(alpha)], wise["confirm8"]["0.0"], confirm8_ids, seed + 1, min_wins=5
    )
    rec_c8 = sel["confirm8_summary"]
    if recomputed_confirm8["psnr_wins"] != rec_c8["psnr_wins"] or recomputed_confirm8["passes_gate"] != rec_c8["passes_gate"]:
        raise ValueError("confirm8 summary mismatch")
    np.testing.assert_allclose(recomputed_confirm8["delta_mean"], rec_c8["delta_mean"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(recomputed_confirm8["paired_95_ci"], rec_c8["paired_95_ci"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(recomputed_confirm8["trimmed_delta_psnr_drop_max"], rec_c8["trimmed_delta_psnr_drop_max"], atol=1e-12, rtol=0)

    expected_pass = bool(recomputed_val12[str(alpha)]["passes_gate"] and recomputed_confirm8["passes_gate"])
    if expected_pass != bool(sel["overall_pass"]):
        raise ValueError("overall_pass mismatch")

    summary = {
        "device": provenance["device"],
        "groups": provenance["groups"],
        "steps": provenance["steps"],
        "train_pairs_count": provenance["train_pairs_count"],
        "train_seconds": train_log["train_seconds"],
        "peak_allocated_bytes": train_log["peak_allocated_bytes"],
        "selected_alpha": alpha,
        "overall_pass": expected_pass,
        "val12_selected": sel["val12_summaries"][str(alpha)],
        "confirm8_selected": rec_c8,
        "training_json_sha256": digest(train_path),
        "wiseft_json_sha256": digest(wise_path),
    }
    if export_path.is_file():
        export = json.loads(export_path.read_text())
        if (not expected_pass or export["provenance"] != provenance or export["alpha"] != alpha
                or export["validation_sha256"] != digest(wise_path)
                or export["candidate_sha256"] != wise["context"]["candidate_sha256"]):
            raise ValueError("Export does not match the confirmed validation candidate")
        if provenance["groups"] == 12 and (
            export.get("folded_parameters") != FOLDED_TRAIN_PARAMS_12G
            or export["deploy_parameters"] != DEPLOY_PARAMS_12G
        ):
            raise ValueError("Export parameter counts mismatch")
        rp = export["refold_parity"]
        float_tol = 5e-4 if provenance["device"] == "Ascend" else 1e-5
        if rp["max_float_abs"] > float_tol or rp["max_uint8_diff"] > 1:
            raise ValueError(f"Export refold parity failed: {rp}")
        summary["export"] = {
            "deploy_parameters": export["deploy_parameters"],
            "ckpt_sha256": export["ckpt_sha256"],
            "kernel_sha256": export["kernel_sha256"],
            "refold_parity": rp,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Stage-2 output/archive directory")
    parser.add_argument("repo", type=Path, help="CV_project repository root")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow verifying local CPU runs without npu.txt")
    parser.add_argument("--evaluation-dir", type=Path, help="Optional directory containing the new WiSE-FT evaluation")
    args = parser.parse_args()
    result = verify_archive(args.archive, args.repo.resolve(), require_ascend=not args.allow_cpu,
                            evaluation_dir=args.evaluation_dir)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
