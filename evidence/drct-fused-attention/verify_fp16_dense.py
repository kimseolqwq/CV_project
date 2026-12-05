"""Check a 910B4 FP16 dense probe archive and recompute its extension criteria."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from verify_standard_drct_benchmark import digest


SHAPES = {"0811": [339, 510], "0891": [510, 417]}
ARMS = ("original", "fused_single", "half_single", "fused_dual", "half_dual")


def verify(directory, repo):
    probe = "probe_drct_fp16_dense.py"
    result = directory / "result.json"
    record = json.loads(result.read_text())
    checksum = digest(result)
    log = (directory / "run.log").read_text().splitlines()
    if f"FP16_DENSE_COMPLETE {checksum}" not in log:
        raise ValueError("Missing matching completion marker")
    if record["device"] != "Ascend" or "910B4" not in (directory / "npu.txt").read_text():
        raise ValueError("Unexpected accelerator")
    source = digest(repo / probe)
    if source != record["source_sha256"] or source != digest(directory / probe):
        raise ValueError("Probe source differs from the frozen file")
    fold = json.loads((repo / "results/drct_projection_fold_cpu.json").read_text())
    tail = json.loads((repo / "results/drct_upsample_fold_probe_cpu.json").read_text())
    weights = {"original": fold["original_sha256"], "folded": fold["folded_sha256"],
               "kernel": tail["coefficients_sha256"]}
    parameters = dict.fromkeys(ARMS, 23565039)
    parameters["original"] = 27580719
    if (record["artifact_sha256"] != weights or record["parameters"] != parameters
            or record["fp16_dense_layers"] != 300):
        raise ValueError("Unexpected weights, parameter counts or precision settings")
    if set(record["rows"]) != set(SHAPES):
        raise ValueError("Unexpected development images or incomplete run")

    rows = {}
    for image_id, shape in SHAPES.items():
        row = record["rows"][image_id]
        scores = row["scores"]
        samples = row["times_ms"]
        if row["lr_hw"] != shape or set(scores) != set(ARMS) or set(samples) != set(ARMS):
            raise ValueError(f"{image_id}: shape or variant mismatch")
        if any(len(quality) != 2 or not all(map(isfinite, quality)) for quality in scores.values()):
            raise ValueError(f"{image_id}: invalid quality metrics")
        if any(len(times) != 6 or any(not isfinite(ms) or ms <= 0 for ms in times)
               for times in samples.values()):
            raise ValueError(f"{image_id}: missing or invalid latency repetitions")
        medians = {arm: median(samples[arm]) for arm in ARMS}
        if medians != row["median_ms"]:
            raise ValueError(f"{image_id}: timing medians differ from raw samples")
        rows[image_id] = {
            "lr_hw": shape,
            "scores": scores,
            "median_ms": medians,
            "latency_change_pct_vs_original": {arm: 100 * (medians[arm] / medians["original"] - 1)
                                               for arm in ARMS[1:]},
            "half_dual_psnr_delta_db": scores["half_dual"][0] - scores["original"][0],
            "half_dual_ssim_delta": scores["half_dual"][1] - scores["original"][1],
            "half_single_psnr_delta_db_vs_fused_single": scores["half_single"][0] - scores["fused_single"][0],
            "half_dual_psnr_delta_db_vs_fused_dual": scores["half_dual"][0] - scores["fused_dual"][0],
        }

    psnr = mean(row["half_dual_psnr_delta_db"] for row in rows.values())
    ssim = mean(row["half_dual_ssim_delta"] for row in rows.values())
    criteria = {
        "both_at_least_five_percent_faster": all(row["median_ms"]["half_dual"]
                                                <= 0.95 * row["median_ms"]["original"]
                                                for row in rows.values()),
        "mean_psnr_gain_at_least_0_02_db": psnr >= 0.02,
        "both_images_gain_psnr": all(row["half_dual_psnr_delta_db"] > 0 for row in rows.values()),
        "mean_ssim_nondecreasing": ssim >= 0,
    }
    return {"result_sha256": checksum, "mindspore": record["mindspore"],
            "parameters": parameters, "rows": rows, "mean_half_dual_psnr_delta_db": psnr,
            "mean_half_dual_ssim_delta": ssim, "criteria": criteria,
            "passes_extension_criteria": all(criteria.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.repo), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
