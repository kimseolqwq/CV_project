"""Check whether the four-view teacher's correction points toward HR on training patches."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stream", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.cache / "manifest.json").read_text())
    high = np.load(args.stream / "hr.npy", mmap_mode="r")
    single, four = [np.load(args.cache / f"{name}.npy", mmap_mode="r") for name in ("single", "four")]
    if single.shape != four.shape or single.shape[1:] != high.shape[1:] or len(single) != manifest["steps"] or len(high) < len(single):
        parser.error("target cache and HR stream shapes differ")
    coefficients = np.array([65.481, 128.553, 24.966], dtype=np.float64) / 255
    values = []
    for step in range(len(single)):
        # The training objective crops four HR pixels. Apply the same crop before computing Y error.
        y = [np.einsum("bcij,c->bij", a[:, :, 4:-4, 4:-4], coefficients)
             for a in (high[step].astype(np.float64) / 255, single[step], four[step])]
        error = y[0] - y[1]
        correction = y[2] - y[1]
        for err, delta in zip(error, correction):
            values.append([np.mean(err**2), np.mean((err-delta)**2), np.mean(err*delta), np.mean(delta**2)])
    stats = np.array(values)
    if not np.isfinite(stats).all() or not (stats[:, :2] > 0).all() or stats[:, 3].sum() == 0:
        raise ValueError("ill-defined correction statistics")
    mse1, mse4, dot, norm = stats.mean(0)
    output = {
        "patches": len(stats), "hr_crop_border": 4, "unit": "unquantized studio-range Y on RGB [0,1]",
        "mean_y_mse_single": mse1, "mean_y_mse_four": mse4,
        "pooled_mse_relative_change": float(mse4 / mse1 - 1),
        "mean_paired_patch_psnr_delta_db": float(np.mean(10 * np.log10(stats[:, 0] / stats[:, 1]))),
        "patches_with_lower_mse": int(np.sum(stats[:, 1] < stats[:, 0])),
        "correction_rms_8bit_y": float(255 * np.sqrt(norm)),
        "pooled_least_squares_correction_multiplier": float(dot / norm),
    }
    with args.output.open("x") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
