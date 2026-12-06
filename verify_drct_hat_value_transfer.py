"""Check the Ascend student archive without rerunning either network."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_drct_hat_value_transfer import TRAIN_COUNT, VALIDATION_IDS
from prepare_hat_l_whole_probe import digest


def check_training(archive, logs, steps):
    repo = Path(__file__).resolve().parent
    expected_order = np.random.default_rng(120607)
    order = (expected_order.permutation(TRAIN_COUNT).tolist() + expected_order.permutation(TRAIN_COUNT).tolist())[:steps]
    provenance = logs["hr"]["provenance"]
    manifest = repo / "results/div2k-value-transfer.json"
    if (provenance["device"] != "Ascend" or "910B4" not in (archive / "npu.txt").read_text() or
            provenance["protocol"] != digest(manifest) or
            provenance["teacher"] != digest(repo / "results/hat_l_whole_probe_manifest.json") or
            any(digest(repo / name) != sha for name, sha in provenance["sources"].items())):
        raise ValueError("Incompatible Ascend device, protocol or source code")
    for arm, run in logs.items():
        merge = run["merge"]
        checks = run["gradient_checks"]
        if (run["provenance"] != provenance or run["order"] != order or len(run["losses"]) != steps or
                not np.isfinite(run["losses"]).all() or run["trainable_parameters"] != 234_240 or
                not 0 <= run["zero_max_abs"] <= 1e-6 or not 0 <= merge["max_float_abs"] <= 1e-5 or
                not 0 <= merge["max_quantized_abs"] <= 1 or merge["parameters"] != 23_565_039 or
                checks["1"] != {"down": 0, "up": 60} or checks["2"]["down"] != 60):
            raise ValueError(f"Invalid training or merging metrics for {arm}")
    return {"device": "Ascend 910B4", "steps_per_arm": steps,
            "arms": {key: {name: log[name] for name in ("train_seconds", "peak_allocated_bytes", "merge")}
                     for key, log in logs.items()}}


def verify(archive):
    smoke = archive / "targets/smoke/smoke.json"
    if smoke.is_file():
        return check_training(archive, json.loads(smoke.read_text()), 2)
    run = archive / "targets/run"
    logs = {arm: json.loads((run / f"{arm}-training.json").read_text()) for arm in ("hr", "hat")}
    verified = check_training(archive, logs, 256)
    endpoint_digests = {arm: digest(run / f"{arm}-merged.npz") for arm in logs}
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    if (any(endpoint_digests[arm] != logs[arm]["weights_sha256"] for arm in logs) or
            result["context"]["endpoints"] != endpoint_digests or
            result["context"]["provenance"] != logs["hr"]["provenance"]):
        raise ValueError("Validation used different endpoints or source code")
    source_hash = digest(result_path)
    if not any(line.startswith(f"VALUE_TRANSFER_COMPLETE {source_hash} ") for line in (archive / "run.log").read_text().splitlines()):
        raise ValueError("Missing matching completion marker")
    rows = result["rows"]
    arms = ("zero", "hr", "hat")
    if set(rows) != set(VALIDATION_IDS) or any(set(row) != set(arms) for row in rows.values()):
        raise ValueError("Incomplete paired validation records")
    scores = np.array([[rows[key][arm] for key in VALIDATION_IDS] for arm in arms])
    if scores.shape != (3, len(VALIDATION_IDS), 2) or not np.isfinite(scores).all():
        raise ValueError("Nonfinite validation scores")
    delta = scores[2] - scores[0]
    psnr, ssim = delta.mean(axis=0)
    wins = int((delta[:, 0] > 0).sum())
    trimmed = float(np.sort(delta[:, 0])[:-1].mean())
    vs_hr = float((scores[2, :, 0] - scores[1, :, 0]).mean())
    registered = psnr >= 0.02 and wins >= 8 and ssim >= 0 and trimmed >= 0.01 and vs_hr >= 0.01
    decision = result["decision"]
    if bool(registered) != decision["screen_passes"] or wins != decision["psnr_wins"]:
        raise ValueError("The screening decision differs from the recorded rows")
    np.testing.assert_allclose([psnr, ssim, trimmed, vs_hr],
                               [*decision["hat_minus_zero"], decision["psnr_gain_without_largest_db"],
                                decision["hat_minus_hr_psnr_db"]], atol=1e-12, rtol=0)
    return {**verified, "verified_result_sha256": source_hash, "report": decision}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive), indent=2, allow_nan=False))
