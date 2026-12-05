"""Verify locked input metadata and recompute the phase transfer decision."""

import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


def verify(plan, result):
    if result["code_sha256"] != plan["code_sha256"]:
        raise ValueError("The phase experiment source differs from the registered source")
    locked = plan["rows"]
    rows = result["rows"]
    if list(rows) != plan["oracle_only_ids"] or set(rows) != set(locked):
        raise ValueError("Image IDs do not match the registered set and order")
    for key, image in rows.items():
        meta = locked[key]
        for field in ("lr_hw", "lr_sha256", "hr_sha256", "candidate"):
            if image[field] != meta[field]:
                raise ValueError(f"{key}: mismatched {field}")
        if set(image["offsets"]) != set(meta["offsets"]) or len(meta["offsets"]) != 16:
            raise ValueError(f"{key}: mismatched candidate offsets")
        for name, offset in image["offsets"].items():
            if {k: v for k, v in offset.items() if k != "score"} != meta["offsets"][name]:
                raise ValueError(f"{key}: mismatched metadata for offset {name}")
            if offset["mac"] > 0.98 * offset["original_mac"]:
                raise ValueError(f"{key}: offset {name} exceeds the MAC budget")
    if result["device"] is None:
        return {"rows_verified": len(rows), "offsets_verified": 16 * len(rows), "device": None}
    if result["device"] != "Ascend" or "means" not in result:
        raise ValueError("Expected a completed Ascend run or a plan-only record")
    return verdict(plan, result)


def score(values):
    if len(values) != 2 or not all(isfinite(v) for v in values):
        raise ValueError(f"Invalid PSNR-Y/SSIM-Y score: {values}")
    return values


def verdict(plan, result):
    paired = {}
    for key, row in result["rows"].items():
        candidates = {name: score(value["score"]) for name, value in row["offsets"].items()}
        oracle = max(candidates, key=lambda name: candidates[name][0])
        if oracle != row["oracle"]:
            raise ValueError(f"{key}: incorrect oracle offset")
        paired[key] = {"original": score(row["original"]), "zero": candidates["0,0"],
                       "seams": candidates[row["candidate"]], "oracle": candidates[oracle],
                       "uniform": [mean(values) for values in zip(*candidates.values())]}
    groups = {name: name for name in ("original", "zero", "seams", "oracle")}
    groups["random_expected"] = "uniform"
    for name, group in groups.items():
        recorded = score(result["means"][name])
        actual = [mean(values) for values in zip(*(r[group] for r in paired.values()))]
        if not all(isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(actual, recorded)):
            raise ValueError(f"Incorrect group mean: {name}")

    gains = {key: values["oracle"][0] - values["zero"][0] for key, values in paired.items()}
    top_two = sorted(gains, key=gains.__getitem__, reverse=True)[:2]
    gate = plan["gate"]
    criteria = {"oracle_mean_db_vs_fused_zero": mean(gains.values()),
                "oracle_mean_db_without_top_two": mean(v for k, v in gains.items() if k not in top_two),
                "oracle_positive_images": sum(v > 0 for v in gains.values()),
                "oracle_mean_ssim_delta": mean(r["oracle"][1] - r["zero"][1] for r in paired.values())}
    if gate.keys() != criteria.keys():
        raise ValueError("Expected the four registered decision criteria")
    return {"decision": "continue" if all(criteria[k] >= target for k, target in gate.items()) else "stop",
            "gate": gate, "measured": criteria, "top_two": top_two, "oracle_gain_db_by_image": gains,
            "seams_mean_db_vs_original": mean(r["seams"][0] - r["original"][0] for r in paired.values()),
            "seams_mean_ssim_vs_original": mean(r["seams"][1] - r["original"][1] for r in paired.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    result_bytes = args.result.read_bytes()
    report = verify(json.loads(args.plan.read_text()), json.loads(result_bytes))
    report["result_sha256"] = sha256(result_bytes).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
