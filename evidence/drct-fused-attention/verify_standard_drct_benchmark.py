"""Recompute paired standard-benchmark quality and latency summaries."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


DATASET_SIZES = {"Set14": 14, "BSD100": 100, "Urban100": 100}
ARMS = ("original", "fused")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(directory, dataset, data, source, weights):
    result = directory / f"{dataset}.json"
    record = json.loads(result.read_text())
    provenance = record["provenance"]
    if (provenance["dataset"] != dataset or provenance["device"] != "Ascend"
            or provenance["source_sha256"] != source or provenance["weights"] != weights):
        raise ValueError(f"{dataset}: provenance mismatch")
    rows = record["rows"]
    stems = [f"img_{i:03d}_SRF_4" for i in range(1, DATASET_SIZES[dataset] + 1)]
    if set(rows) != set(stems) or set(provenance["pairs_sha256"]) != set(stems):
        raise ValueError(f"{dataset}: incomplete evaluation")
    if record["parameters"] != {"original": 27580719, "fused": 23565039}:
        raise ValueError(f"{dataset}: unexpected parameter counts")
    for stem in stems:
        pair = [data / dataset / "image_SRF_4" / f"{stem}_{kind}.png" for kind in ("LR", "HR")]
        if [digest(item) for item in pair] != provenance["pairs_sha256"][stem]:
            raise ValueError(f"{dataset} {stem}: different source pixels")

    scores = {arm: np.array([rows[stem]["scores"][arm] for stem in stems]) for arm in ARMS}
    means = {arm: series.mean(axis=0).tolist() for arm, series in scores.items()}
    for arm in ARMS:
        if scores[arm].shape != (len(stems), 2) or not np.isfinite(scores[arm]).all():
            raise ValueError(f"{dataset}: invalid per-image metrics")
        np.testing.assert_allclose(means[arm], record["means"][arm], rtol=0, atol=1e-12)
    delta = scores["fused"] - scores["original"]
    draws = np.random.default_rng(1205).integers(0, len(stems), (20000, len(stems)))
    intervals = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()

    ordered = sorted(stems, key=lambda stem: (np.prod(rows[stem]["lr_hw"]), stem))
    selected = {ordered[i] for i in (0, len(stems) // 2, len(stems) - 1)}
    timed = {stem for stem, row in rows.items() if "times_ms" in row}
    if selected != timed:
        raise ValueError(f"{dataset}: unexpected timing images")
    timings = {}
    for stem in sorted(timed):
        row = rows[stem]
        samples = row["times_ms"]
        if any(len(samples[arm]) != 6 or any(t <= 0 or not np.isfinite(t) for t in samples[arm])
               for arm in ARMS):
            raise ValueError(f"{dataset} {stem}: invalid timing repetitions")
        medians = {arm: median(samples[arm]) for arm in ARMS}
        if medians != row["median_ms"]:
            raise ValueError(f"{dataset} {stem}: mismatched timing medians")
        timings[stem] = {"lr_hw": row["lr_hw"], "median_ms": medians,
                         "latency_change_pct": 100 * (medians["fused"] / medians["original"] - 1)}
    checksum = digest(result)
    if f"BENCHMARK_COMPLETE {dataset} {checksum}" not in (directory / f"{dataset}.log").read_text():
        raise ValueError(f"{dataset}: no matching completion digest")
    return {"images": len(stems), "parameters": record["parameters"], "means": means,
            "fused_minus_original": delta.mean(axis=0).tolist(), "paired_95_percent_ci": intervals,
            "psnr_win_tie_loss": [int((delta[:, 0] > 0).sum()), int((delta[:, 0] == 0).sum()),
                                  int((delta[:, 0] < 0).sum())],
            "timings": timings, "result_sha256": checksum}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("directory", "data", "repo"):
        p.add_argument(field, type=Path)
    p.add_argument("--datasets", nargs="+", choices=DATASET_SIZES, default=list(DATASET_SIZES),
                   help="verify only datasets with completed results and logs in the archive")
    args = p.parse_args()
    code = "benchmark_drct_fused_x4.py"
    source = digest(args.repo / code)
    if source != digest(args.directory / code) or "910B4" not in (args.directory / "npu.txt").read_text():
        raise ValueError("Source or hardware mismatch")
    fold = json.loads((args.repo / "results/drct_projection_fold_cpu.json").read_text())
    tail = json.loads((args.repo / "results/drct_upsample_fold_probe_cpu.json").read_text())
    weights = {"original": fold["original_sha256"], "folded": fold["folded_sha256"],
               "kernel": tail["coefficients_sha256"]}
    report = {dataset: verify(args.directory, dataset, args.data, source, weights)
              for dataset in args.datasets}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
