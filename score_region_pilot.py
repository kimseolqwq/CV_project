"""Fit the region selector on training IDs and evaluate frozen routing on validation IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from region_pilot import FEATURES, REGIONS, TRAIN, VALID

METRICS = ("psnr_y", "ssim_y", "seam_mse_y")


def matrix(row):
    return np.asarray([row["options"][k]["features"] for k in REGIONS], dtype=np.float64)


def fit(training):
    x = np.stack([matrix(row) for row in training])
    y = np.asarray([[row["options"][k]["mse_reduction"] for k in REGIONS] for row in training])
    # Remove image-level difficulty: only relative reductions within an image affect the choice.
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    x = x.reshape(-1, len(FEATURES))
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    x /= scale
    coef = np.linalg.solve(x.T @ x + np.eye(len(FEATURES)), x.T @ y.ravel())
    return {"features": list(FEATURES), "regions": list(REGIONS), "ridge": 1.0,
            "scale": scale.tolist(), "coefficients": coef.tolist()}


def fit_diagnostics(training):
    edges = np.asarray([r["options"][k]["features"][0] for r in training for k in REGIONS])
    gains = np.asarray([r["options"][k]["mse_reduction"] for r in training for k in REGIONS])
    cuts = np.quantile(edges, [.25, .5, .75])
    groups = np.searchsorted(cuts, edges, side="right")
    gains_by_bin = [float(gains[groups == i].mean()) if np.any(groups == i) else float(gains.mean())
                    for i in range(4)]
    # Zero out the final two columns to keep the same regularization and feature order.
    masked = [{"options": {key: {**r["options"][key], "features": [*r["options"][key]["features"][:3], 0., 0.]}
                           for key in REGIONS}} for r in training]
    return {"lr_only": fit(masked), "edge_cuts": cuts.tolist(), "gain_by_bin": gains_by_bin}


def diagnostic_choices(row, diagnostics):
    x = matrix(row)
    bins = np.searchsorted(diagnostics["edge_cuts"], x[:, 0], side="right")
    best = max(range(len(REGIONS)), key=lambda i: (diagnostics["gain_by_bin"][bins[i]], x[i, 0]))
    return {"edge_lut": list(REGIONS)[best], "lr_only": choose(x, diagnostics["lr_only"])}


def choose(features, selector):
    if selector["features"] != list(FEATURES) or selector["regions"] != list(REGIONS):
        raise ValueError("Selector feature or region order mismatch")
    x = np.asarray(features, dtype=np.float64)
    if x.shape != (len(REGIONS), len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid region descriptors")
    scores = ((x - x.mean(axis=0)) / np.asarray(selector["scale"])) @ np.asarray(selector["coefficients"])
    return list(REGIONS)[int(np.argmax(scores))]


def evaluate(row, selector, diagnostics):
    options = row["options"]
    selected = {"fixed": "top", "edge": max(REGIONS, key=lambda k: options[k]["features"][0]),
                "learned": choose(matrix(row), selector),
                "oracle": max(REGIONS, key=lambda k: options[k]["mse_reduction"])}
    selected.update(diagnostic_choices(row, diagnostics))
    scores = {k: row[k] for k in ("compact", "dense_drct")}
    for policy, region in selected.items():
        scores[policy] = {k: options[region][k] for k in METRICS}
    scores["random"] = {k: float(np.mean([options[r][k] for r in REGIONS])) for k in METRICS}
    return {"image": row["image"], "choices": selected, "scores": scores}


def summarize(rows, a, b, idx):
    delta = np.array([r["scores"][a]["psnr_y"] - r["scores"][b]["psnr_y"] for r in rows])
    return {"delta_db": float(delta.mean()), "wins": int(np.sum(delta > 0)), "ties": int(np.sum(delta == 0)),
            "ci95_image_bootstrap": np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.run/"config.json").read_text())
    if config["features"] != list(FEATURES):
        raise ValueError("Unexpected pilot configuration")
    splits = {}
    fingerprints = {}
    for split, ids in [("train", TRAIN), ("valid", VALID)]:
        splits[split] = []
        for idx in ids:
            raw = (args.run/f"{idx:04}.json").read_bytes()
            row = json.loads(raw)
            if (row["image"], row["split"]) != (idx, split) or set(row["options"]) != set(REGIONS):
                raise ValueError(f"Unexpected record for {idx}")
            fingerprints[str(idx)] = hashlib.sha256(raw).hexdigest()
            splits[split].append(row)
    selector = fit(splits["train"])
    diagnostics = fit_diagnostics(splits["train"])
    rows = [evaluate(row, selector, diagnostics) for row in splits["valid"]]
    means = {method: {key: float(np.mean([r["scores"][method][key] for r in rows])) for key in values}
             for method, values in rows[0]["scores"].items()}
    boot = np.random.default_rng(13).integers(len(rows), size=(10000, len(rows)))
    contrasts = {f"{a}_minus_{b}": summarize(rows, a, b, boot)
                 for a, b in [("learned", "edge"), ("learned", "random"), ("oracle", "edge"),
                              ("oracle", "learned"), ("learned", "dense_drct"), ("learned", "compact"),
                              ("learned", "edge_lut"), ("learned", "lr_only")]}
    result = {"config": config, "training_ids": list(TRAIN), "validation_ids": list(VALID),
              "raw_record_sha256": fingerprints, "selector": selector, "diagnostics": diagnostics, "mean": means, "paired": contrasts,
              "per_image": rows}
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(contrasts, indent=2))


if __name__ == "__main__":
    main()
