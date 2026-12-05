"""Measure the per-image single-view selection ceiling on fixed DIV2K crops."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge
from measure_drct_views import predict_float, transform
from pilot_drct_head import crop, save_record
from probe_drct_edge_phase import score
from region_pilot import digest, load_model

IDS = (810, 822, 834, 846, 858, 870, 882, 894)
POSITIONS = ((1, 1), (2, 2), (3, 3))
FLIPS = {
    "identity": (False, False),
    "rotate180": (True, True),
    "horizontal": (False, True),
    "vertical": (True, False),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    p.add_argument(
        "--save-validation", type=Path, help="cache identity predictions for the edge/phase probe"
    )
    a = p.parse_args()
    if a.output.exists() or (a.save_validation and a.save_validation.exists()):
        p.error("choose new output paths")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    net = load_model(DRCTLarge(), a.checkpoint)
    teacher_hash = digest(a.checkpoint)
    record = {
        "device": a.device,
        "teacher_sha256": teacher_hash,
        "positions_quarters": POSITIONS,
        "input_lr_side": 48,
        "scored_lr_side_before_metric_shave": 32,
        "rows": {},
    }
    cached = []
    for n in IDS:
        scores = {name: [] for name in (*FLIPS, "ensemble")}
        for pos in POSITIONS:
            low, high = crop(a.data, "valid", n, pos)
            lr = np.rint(low[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            hr = np.rint(high[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            predictions = []
            for name, (fy, fx) in FLIPS.items():
                v = predict_float(net, transform(lr, False, fy, fx))
                sr = transform(v, False, fy, fx, inverse=True)
                predictions.append(sr)
                scores[name].append(score(hr, sr, 32))
            if a.save_validation:
                cached.append((predictions[0], hr, n, pos))
            scores["ensemble"].append(score(hr, np.mean(predictions, axis=0), 32))
        record["rows"][str(n)] = {k: np.mean(v, axis=0).tolist() for k, v in scores.items()}
        save_record(a.output, record)
        print(n, flush=True)
    if cached:
        values, highs, ids, positions = zip(*cached)
        np.savez(
            a.save_validation,
            single=values,
            high=highs,
            ids=ids,
            positions=positions,
            teacher_sha256=teacher_hash,
        )


if __name__ == "__main__":
    main()
