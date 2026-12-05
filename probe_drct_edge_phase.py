"""Estimate four-view luminance corrections from directional differences in a single SR output."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_set14 import metrics

Y = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def features(rgb):
    y = rgb @ Y
    h, w = y.shape
    pad = np.pad(y, 2, mode="reflect")

    def shift(dy, dx):
        return pad[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    base = []
    for r in (1, 2):
        lx, rx = shift(0, -r), shift(0, r)
        ty, by = shift(-r, 0), shift(r, 0)
        base.extend(
            [
                (rx - lx) / 2,
                (by - ty) / 2,
                lx + rx - 2 * y,
                ty + by - 2 * y,
                (shift(r, r) - shift(r, -r) - shift(-r, r) + shift(-r, -r)) / 4,
            ]
        )
    gx, gy = abs(base[0]), abs(base[1])
    contrast = gx + gy
    edge = contrast / (contrast + 8 / 255)
    direction = (gx - gy) / (contrast + 8 / 255)
    x = np.stack(base, axis=-1)
    return np.concatenate([x, x * edge[..., None], x * direction[..., None]], axis=-1)


def fit(single, four, patches):
    width = features(single[0]).shape[-1]
    gram = np.zeros((16, width, width))
    rhs = np.zeros((16, width))
    for sr, target in zip(single[:patches], four[:patches]):
        f = features(sr)[4:-4, 4:-4]
        err = ((target - sr) @ Y)[4:-4, 4:-4]
        for group in range(16):
            y, x = divmod(group, 4)
            rows = f[y::4, x::4].reshape(-1, width).astype(np.float64)
            gram[group] += rows.T @ rows
            rhs[group] += rows.T @ err[y::4, x::4].ravel()

    def solve(g, r):
        return np.linalg.solve(g + np.eye(width) * (0.01 * np.trace(g) / width), r)

    return {
        "shared": np.tile(solve(gram.sum(0), rhs.sum(0)), (16, 1)).astype(np.float32),
        "phase": np.stack([solve(g, r) for g, r in zip(gram, rhs)]).astype(np.float32),
    }


def apply(feature, coef):
    delta = np.empty(feature.shape[:2], np.float32)
    for group, weights in enumerate(coef):
        y, x = divmod(group, 4)
        delta[y::4, x::4] = feature[y::4, x::4] @ weights
    return delta


def score(hr, sr, margin):
    def pic(x):
        x = x[margin:-margin, margin:-margin] if margin else x
        if x.dtype != np.uint8:
            x = np.rint(255 * np.clip(x, 0, 1)).astype(np.uint8)
        return Image.fromarray(x)

    return metrics(pic(hr), pic(sr))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "stream", "validation", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    m = json.loads((a.cache / "manifest.json").read_text())
    import hashlib

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    for name, h in m["target_sha256"].items():
        if digest(a.cache / f"{name}.npy") != h:
            p.error("target digest mismatch")
    if digest(a.stream / "hr.npy") != m["stream_sha256"]["hr.npy"]:
        p.error("HR stream mismatch")
    arrays = [np.load(a.cache / f"{k}.npy", mmap_mode="r") for k in ("single", "four")]

    def images(a):
        return a.reshape(-1, *a.shape[2:]).transpose(0, 2, 3, 1)

    single, four = map(images, arrays)
    high = images(np.load(a.stream / "hr.npy", mmap_mode="r"))
    if len(single) != 96:
        p.error("this pilot requires the fixed 96-patch cache")
    with np.load(a.validation) as val:
        if val["teacher_sha256"].item() != m["teacher_sha256"]:
            p.error("validation uses a different teacher")
        val_sr, val_hr, ids = val["single"], val["high"], val["ids"]
    coef = fit(single, four, 80)
    ratios = {k: 0.0 for k in coef}
    denom = 0.0
    held = {k: [] for k in ("baseline", "shared", "phase", "four")}
    for sr, target, hr in zip(single[80:], four[80:], high[80:96]):
        feat = features(sr)
        err = (target - sr) @ Y
        denom += np.sum(err[4:-4, 4:-4].astype(np.float64) ** 2)
        held["baseline"].append(score(hr, sr, 0))
        held["four"].append(score(hr, target, 0))
        for name, weights in coef.items():
            delta = apply(feat, weights)
            ratios[name] += np.sum((err - delta)[4:-4, 4:-4].astype(np.float64) ** 2)
            held[name].append(score(hr, sr + delta[..., None], 0))
    rows = {}
    for n in sorted(set(ids)):
        row = {name: [] for name in ("baseline", *coef)}
        for sr, hr in zip(val_sr[ids == n], val_hr[ids == n]):
            feat = features(sr)
            row["baseline"].append(score(hr, sr, 32))
            for name, weights in coef.items():
                row[name].append(score(hr, sr + apply(feat, weights)[..., None], 32))
        rows[str(n)] = {k: np.mean(v, axis=0).tolist() for k, v in row.items()}
    a.output.mkdir(exist_ok=False, parents=True)
    np.savez(a.output / "coefficients.npz", **coef)
    result = {
        "teacher_sha256": m["teacher_sha256"],
        "fit_patches": 80,
        "heldout_patches": 16,
        "validation_positions_quarters": [[1, 1], [2, 2], [3, 3]],
        "input_lr_size": 48,
        "scored_lr_before_metric_shave": 32,
        "heldout_residual_mse_relative_to_zero": {k: v / denom for k, v in ratios.items()},
        "heldout_training_patch_means": {k: np.mean(v, axis=0).tolist() for k, v in held.items()},
        "validation_crop_means_by_image": rows,
    }
    (a.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
