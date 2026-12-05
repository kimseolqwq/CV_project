"""Estimate the oracle PSNR gain of a small second-view region on cached training images."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_set14 import luminance, metrics


def calculate(hr, zero, ensemble, low):
    side, border = 32, 4
    labels = np.arange(16).reshape(4, 4).repeat(side, axis=0).repeat(side, axis=1)
    interior = np.s_[border:-border, border:-border]
    truth, first, second = [luminance(Image.fromarray(rgb))[interior] for rgb in (hr, zero, ensemble)]
    first_error, second_error = (truth - first)**2, (truth - second)**2
    base_sse = first_error.sum()
    gain = np.bincount(labels[interior].ravel(), (first_error - second_error).ravel(), minlength=16)

    def psnr_delta(sse_gain):
        return 10 * np.log10(base_sse / (base_sse - sse_gain))

    lr_y = luminance(Image.fromarray(low))[16:-16, 16:-16]
    gx, gy = np.diff(lr_y, axis=1, append=lr_y[:, -1:]), np.diff(lr_y, axis=0, append=lr_y[-1:])
    edge = (gx**2 + gy**2).reshape(4, 8, 4, 8).sum(axis=(1, 3)).ravel()
    best, strongest_edge = int(gain.argmax()), int(edge.argmax())
    oracle = zero.copy()
    if gain[best] > 0:
        y, x = divmod(best, 4)
        area = np.s_[side*y:side*(y+1), side*x:side*(x+1)]
        oracle[area] = ensemble[area]
    ref = Image.fromarray(hr)
    base = metrics(ref, Image.fromarray(zero))
    rgb_oracle = metrics(ref, Image.fromarray(oracle))
    np.testing.assert_allclose(rgb_oracle[0] - base[0], psnr_delta(max(0, gain[best])), atol=1e-11, rtol=0)
    return {
        "oracle_tile": best if gain[best] > 0 else None,
        "edge_tile": strongest_edge,
        "oracle_psnr_gain": float(rgb_oracle[0] - base[0]),
        "oracle_ssim_gain": float(rgb_oracle[1] - base[1]),
        "random_psnr_gain": float(np.mean(psnr_delta(gain))),
        "edge_psnr_gain": float(psnr_delta(gain[strongest_edge])),
        "global_psnr_gain": float(psnr_delta(base_sse - second_error.sum())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bank = args.training_assets / "training-inputs.npz"
    with bank.open("rb") as f:
        sha = file_digest(f, "sha256").hexdigest()
    meta = json.loads((args.training_assets / "training-inputs.json").read_text())
    if sha != meta["sha256"]:
        raise ValueError("Unrecognized training bank")
    with np.load(bank) as data:
        sr = [np.rint(255 * np.clip(data[name], 0, 1)).astype(np.uint8) for name in ("zero", "ensemble")]
        rows = {str(idx): calculate(hr, zero, dual, lr) for idx, hr, zero, dual, lr in
                zip(meta["ids"], data["hr"], *sr, data["lr"], strict=True)}
    results = {name: [row[name] for row in rows.values()] for name in rows[next(iter(rows))]
               if name.endswith("_gain")}
    report = {"input_sha256": sha, "split": "train", "eligible_area": 0.0625, "rows": rows,
              "summary": {name: {"mean": float(np.mean(values)), "wins": int(np.sum(np.array(values) > 0))}
                          for name, values in results.items()}}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
