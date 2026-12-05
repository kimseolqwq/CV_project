"""Fit a training-only LR orientation rule and compare it with fixed views on validation crops."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from measure_drct_views import transform
from pilot_drct_head import crop, save_record, SIDE
from probe_drct_edge_phase import score, Y
from probe_drct_orientations import FLIPS, IDS, POSITIONS
from region_pilot import digest, load_model


def descriptor(low):
    luma = low @ Y
    dx = (luma[1:-1, 2:] - luma[1:-1, :-2]) / 2
    dy = (luma[2:, 1:-1] - luma[:-2, 1:-1]) / 2
    central = luma[1:-1, 1:-1]
    centered = central - central.mean()
    h, w = central.shape
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    strength = abs(dx) + abs(dy)
    return np.array(
        [
            np.mean(xx * centered),
            np.mean(yy * centered),
            np.mean(xx * yy * centered),
            np.mean(xx * strength),
            np.mean(yy * strength),
            np.mean(xx * yy * strength),
            np.mean(dx * abs(dx)),
            np.mean(dy * abs(dy)),
            np.mean(dx * dy),
            np.mean(dx * abs(dy)),
            np.mean(dy * abs(dx)),
            np.mean(dx * dy * strength),
        ]
    )


def orient(low):
    return [transform(low, False, fy, fx) for fy, fx in FLIPS.values()]


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "validation_scores", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output file")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    net = load_model(DRCTLarge(), a.checkpoint)
    mask = ms.Tensor(shifted_mask(SIDE, SIDE))
    xs = []
    labels = []
    training_ids = range(7, 800, 25)
    for n in training_ids:
        low, high = crop(a.data, "train", n)
        views = orient(low[0].transpose(1, 2, 0))
        batch = np.ascontiguousarray(np.stack(views).transpose(0, 3, 1, 2))
        predictions = net(ms.Tensor(batch), mask).asnumpy()
        hr = np.rint(255 * high[0].transpose(1, 2, 0)).astype(np.uint8)
        quality = []
        for v, (fy, fx) in zip(predictions, FLIPS.values()):
            sr = transform(v.transpose(1, 2, 0), False, fy, fx, inverse=True)
            quality.append(score(hr, sr, 32)[0])
        if not np.isfinite(quality).all():
            continue
        xs.append(np.stack([descriptor(v) for v in views]))
        labels.append(quality)
    x = np.stack(xs)
    y = np.array(labels)
    # Learn relative quality among the four presentations of each sample.
    x -= x.mean(axis=1, keepdims=True)
    scale = np.sqrt((x * x).mean(axis=(0, 1))).clip(1e-8)
    design = (x / scale).reshape(-1, len(scale))
    centered = (y - y.mean(axis=1, keepdims=True)).ravel()
    w = np.linalg.solve(
        design.T @ design + len(design) * 0.1 * np.eye(len(scale)), design.T @ centered
    )
    names = list(FLIPS)
    fixed = names[int(y.mean(axis=0).argmax())]
    val = json.loads(a.validation_scores.read_text())
    if val["teacher_sha256"] != digest(a.checkpoint) or val["device"] != a.device:
        p.error("use matching validation scores")
    result = {}
    for n in IDS:
        f = []
        for pos in POSITIONS:
            low, _ = crop(a.data, "valid", n, pos)
            f.append([descriptor(v) for v in orient(low[0].transpose(1, 2, 0))])
        features = np.mean(f, axis=0)
        choice = names[int(np.argmax((features - features.mean(axis=0)) / scale @ w))]
        row = val["rows"][str(n)]
        best = max(names, key=lambda k: row[k][0])
        result[str(n)] = {
            "choice": choice,
            "oracle_choice": best,
            "chosen": row[choice],
            "oracle": row[best],
            "identity": row["identity"],
            "fixed": row[fixed],
            "ensemble": row["ensemble"],
        }
    save_record(
        a.output,
        {
            "device": a.device,
            "teacher_sha256": val["teacher_sha256"],
            "training_ids": list(training_ids),
            "usable_training_crops": len(y),
            "best_training_fixed_view": fixed,
            "train_fixed_view_mean_psnr": dict(zip(names, y.mean(0))),
            "scale": scale.tolist(),
            "weights": w.tolist(),
            "rows": result,
        },
    )
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
