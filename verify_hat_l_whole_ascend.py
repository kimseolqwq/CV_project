"""Verify the archived HAT-L run and recompute paired whole-image statistics."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_hat_l_whole_probe import IDS, digest
from probe_hat_l_whole_ascend import decision, find_pairs


ARMS = ("drct_l", "hat_l")
REGIONS = ("whole", "matched_center_from_whole", "matched_center_from_crop")


def verify(archive, data):
    repo = Path(__file__).resolve().parent
    source = archive / "result.json"
    record = json.loads(source.read_text())
    result_sha256 = digest(source)
    completion = f"HAT_L_WHOLE_COMPLETE {result_sha256} "
    if not any(line.startswith(completion) for line in (archive / "run.log").read_text().splitlines()):
        raise ValueError("No matching completed run")
    manifest = archive / "kit/protocol.json"
    frozen = repo / "results/hat_l_whole_probe_manifest.json"
    expected_hashes = {"protocol_sha256": digest(frozen),
                       "drct_ema_sha256": "c6c4861359a8984d86e78839d07d58df0b3ace8471560045a59595c2e8d2154c"}
    for name, field in (("probe_hat_l_whole_ascend.py", "source_sha256"),
                        ("hat_l_mindspore.py", "architecture_sha256")):
        expected_hashes[field] = digest(repo / name)
        if digest(archive / name) != expected_hashes[field]:
            raise ValueError(f"Archived program differs: {name}")
    provenance = record["provenance"]
    if (provenance["device"] != "Ascend" or "910B4" not in (archive / "npu.txt").read_text()
            or digest(manifest) != expected_hashes["protocol_sha256"]
            or any(provenance[key] != value for key, value in expected_hashes.items())):
        raise ValueError("Device, input manifest or weight provenance differs")
    calibration = record["calibration"]
    limits = {"float_max_abs": 2e-4, "float_rmse": 2e-5, "uint8_max_abs": 1}
    if set(calibration) != set(limits) or any(not 0 <= calibration[k] <= limit for k, limit in limits.items()):
        raise ValueError("Checkpoint conversion calibration did not pass")

    rows = record["rows"]
    pairs, missing = find_pairs(json.loads(manifest.read_text()), [data])
    if set(rows) != set(IDS) or missing:
        raise ValueError(f"Incomplete recorded images or local data mismatch: {missing}")
    for key, row in rows.items():
        lr_path, hr_path = pairs[key]
        with Image.open(lr_path) as lr, Image.open(hr_path) as hr:
            if row["lr_hw"] != [lr.height, lr.width] or (hr.width // 4, hr.height // 4) != lr.size:
                raise ValueError(f"Unexpected image geometry: {key}")
        for region in REGIONS:
            scores = row[region]
            if set(scores) != set(ARMS) or any(len(v) != 2 or not all(map(isfinite, v)) for v in scores.values()):
                raise ValueError(f"Invalid scores: {key} {region}")
    screen = decision(rows)
    if screen != record["decision"]:
        raise ValueError("Reported screening decision differs from the image scores")

    rng = np.random.default_rng(1206)
    resamples = rng.integers(0, len(IDS), size=(20000, len(IDS)))
    summary = {}
    for region in REGIONS:
        scores = np.array([[rows[key][region][arm] for key in IDS] for arm in ARMS])
        delta = scores[1] - scores[0]
        limits = np.quantile(delta[resamples].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
        summary[region] = {"means": dict(zip(ARMS, scores.mean(axis=1).tolist())),
                           "hat_minus_drct": delta.mean(axis=0).tolist(), "paired_95_percent_ci": limits,
                           "psnr_wins": int((delta[:, 0] > 0).sum())}
    return {"result_sha256": result_sha256, "images": len(IDS), "calibration": calibration,
            "summary": summary, "decision": screen}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.data), indent=2, allow_nan=False))
