"""Post-pilot comparison of refinement area allocation on a fixed batch of 16 development crops."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strong_summary", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output")
    result = json.loads(args.strong_summary.read_text())
    rows = result["per_image"]
    ids = [r["image"] for r in rows]
    if ids != list(range(801, 892, 6)):
        raise ValueError("Expected the original 16 validation images")
    num_full = 12
    raw = [json.loads((args.observations/f"{i:04}.json").read_text()) for i in ids]
    # Top and bottom LR cores have equal areas and partition the whole LR image.
    edges = np.array([sum(r["options"][k]["features"][0] for k in ["top", "bottom"])/2 for r in raw])
    fast = np.array([r["scores"]["rlfn"]["psnr_y"] for r in rows])
    full = np.array([r["scores"]["dense_drct"]["psnr_y"] for r in rows])
    gains = full-fast
    edge_order = np.argsort(-edges, kind="stable")[:num_full]
    oracle_order = np.argsort(-gains, kind="stable")[:num_full]
    by_edge = fast.copy()
    by_edge[edge_order] = full[edge_order]
    oracle = fast.copy()
    oracle[oracle_order] = full[oracle_order]
    half = np.array([r["scores"]["edge"]["psnr_y"] for r in rows])
    random = fast+gains*num_full/len(rows)
    total = num_full*64*64
    assert total == len(rows)*48*64
    methods = {"half_by_edge": half, "full_or_skip_edge": by_edge,
               "full_or_skip_random_expectation": random, "full_or_skip_oracle": oracle}
    out = {"scope": "Post-hoc diagnostic, same fixed development batch; equal DRCT LR pixels, not equal latency.",
           "teacher_lr_pixels": total, "num_full": num_full, "mean_psnr_y": {k: float(v.mean()) for k,v in methods.items()},
           "edge_ids": sorted(ids[i] for i in edge_order), "oracle_ids": sorted(ids[i] for i in oracle_order),
           "per_image": [{"image": i, "edge_score": float(edges[n]), **{k: float(v[n]) for k,v in methods.items()}}
                         for n,i in enumerate(ids)]}
    with args.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out["mean_psnr_y"])


if __name__ == "__main__":
    main()
