"""Select a CompactSR checkpoint from five fixed DIV2K center-crop evaluations."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

STEPS = (1200, 2400, 3600, 4800, 6000)


def select(run):
    rows = []
    for step in STEPS:
        path = run / ("baseline.ckpt" if step == STEPS[-1] else f"step-{step}.ckpt")
        score = json.loads((run / f"centers-{step}.json").read_text())
        images = score["images"]
        if (score["checkpoint"] != path.name or score["model"] != "baseline" or
                (score["lr_side"], score["lr_halo"]) != (64, 24) or
                [r["image"] for r in images] != [f"{i:04}" for i in range(801, 901)]):
            raise ValueError(f"Unexpected center evaluation at step {step}")
        averages = {k: mean(r[k] for r in images) for k in ("psnr_y", "ssim_y")}
        if not all(math.isfinite(v) and math.isclose(v, score["mean"][k], rel_tol=1e-12)
                   for k, v in averages.items()):
            raise ValueError(f"Invalid mean at step {step}")
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        recorded_digest = score.get("checkpoint_sha256")
        if recorded_digest is not None and digest != recorded_digest:
            raise ValueError(f"Checkpoint changed since evaluation at step {step}")
        rows.append({"step": step, "weights": path.name, "sha256": digest, **averages})
    best = max(rows, key=lambda r: (r["psnr_y"], -r["step"]))
    return {"rule": "Highest average DIV2K center PSNR-Y, earliest step on ties",
            "candidates": rows, "selected_step": best["step"], "selected_weights": best["weights"],
            "selected_sha256": best["sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = select(args.run)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["selected_weights"], flush=True)


if __name__ == "__main__":
    main()
