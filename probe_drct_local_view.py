"""Use a fixed share of folded DRCT's saved MACs to run one additional local flipped view."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, predict_drct_float, reflect_pad_rgb
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model
from train_div2k import load_pair

IDS = (804, 816, 828, 840, 852, 876, 888, 900)
HALO = 16


def rectangles(padded):
    h, w = padded.shape[:2]
    # Each dimension is window-aligned. The 12% cap includes the unscored halo.
    shapes = [(y, x) for y in range(3 * WINDOW, h + 1, WINDOW)
              for x in range(3 * WINDOW, w + 1, WINDOW) if 100 * x * y <= 12 * h * w]
    if not shapes:
        return None
    rh, rw = max(shapes, key=lambda s: ((s[0] - 2 * HALO) * (s[1] - 2 * HALO),
                                         -abs(np.log((s[1] / s[0]) / (w / h)))))
    lum = padded.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    dy, dx = np.gradient(lum)
    integral = np.pad(np.cumsum(np.cumsum(dx**2 + dy**2, axis=0), axis=1), ((1, 0), (1, 0)))

    def texture(box):
        y, x = box
        y1, x1, y2, x2 = y + HALO, x + HALO, y + rh - HALO, x + rw - HALO
        return integral[y2, x2] - integral[y2, x1] - integral[y1, x2] + integral[y1, x1]

    origins = [(y, x) for y in range(0, h - rh + 1, WINDOW) for x in range(0, w - rw + 1, WINDOW)]
    central = min(origins, key=lambda s: (2 * s[0] + rh - h)**2 + (2 * s[1] + rw - w)**2)
    return (rh, rw), {"texture": max(origins, key=texture), "center": central}


def blend_view(model, padded, base, shape, origin):
    y, x = origin
    h, w = shape
    rect = padded[y:y + h, x:x + w]
    flipped = predict_drct_float(model, rect[:, ::-1])[:, ::-1]
    margin = 4 * HALO
    core = flipped[margin:-margin, margin:-margin]
    hh, ww = core.shape[:2]
    rows, cols = np.indices((hh, ww))
    distance = np.minimum.reduce([rows + 1, cols + 1, hh - rows, ww - cols])
    mix = (0.5 * np.minimum(distance / 16, 1))[..., None].astype(np.float32)
    result = base.copy()
    top, left = (y + HALO) * 4, (x + HALO) * 4
    target = result[top:top + hh, left:left + ww]
    target += mix * (core - target)
    return result


def predict_local_view(model, low):
    """Deploy the texture rule with at most one additional network pass."""
    h, w = low.shape[:2]
    padded = reflect_pad_rgb(low)
    rgb = predict_drct_float(model, padded)
    selected = rectangles(padded)
    if selected is not None:
        shape, origins = selected
        rgb = blend_view(model, padded, rgb, shape, origins["texture"])
    return Image.fromarray(np.rint(np.clip(rgb[:4*h, :4*w], 0, 1) * 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    p.add_argument("--crop", type=int, default=192, help="center LR crop; use zero for full images")
    p.add_argument("--ids", type=int, nargs="+", default=list(IDS), choices=range(801, 901))
    a = p.parse_args()
    if a.output.exists() or a.crop < 0 or len(set(a.ids)) != len(a.ids):
        p.error("use a new output and a nonnegative crop size")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    model = load_model(DRCTLarge(fold_projections=True), a.checkpoint)
    record = {"device": a.device, "mindspore": ms.__version__, "sha256": digest(a.checkpoint),
              "crop_lr": a.crop, "halo_lr": HALO, "max_extra_area_fraction": 0.12, "ids": a.ids, "rows": {}}
    for n in a.ids:
        key = f"{n:04d}"
        low, high = load_pair(a.data / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png",
                              a.data / "DIV2K_valid_HR" / f"{key}.png")
        if a.crop:
            if min(low.shape[:2]) < a.crop:
                raise ValueError("crop larger than LR input")
            y, x = ((s - a.crop) // 2 for s in low.shape[:2])
            low = low[y:y + a.crop, x:x + a.crop]
            high = high[4*y:4*(y + a.crop), 4*x:4*(x + a.crop)]
        padded = reflect_pad_rgb(low)
        h, w = low.shape[:2]
        base = predict_drct_float(model, padded)
        reference = Image.fromarray(high)

        def evaluate(rgb):
            image = Image.fromarray(np.rint(np.clip(rgb[:4*h, :4*w], 0, 1) * 255).astype(np.uint8))
            return [float(v) for v in metrics(reference, image)]

        row = {"lr_hw": [h, w], "padded_lr_hw": list(padded.shape[:2]), "base": evaluate(base)}
        selection = rectangles(padded)
        if selection is None:
            row.update(texture=row["base"], center=row["base"], extra_fraction=0.0)
        else:
            shape, origins = selection
            area_fraction = (shape[0] * shape[1]) / (padded.shape[0] * padded.shape[1])
            row.update(shape=shape, origins=origins, extra_fraction=area_fraction)
            for arm, origin in origins.items():
                row[arm] = evaluate(blend_view(model, padded, base, shape, origin))
        record["rows"][key] = row
        save_record(a.output, record)
        print(key, flush=True)
    record["mean"] = {arm: np.mean([r[arm] for r in record["rows"].values()], axis=0).tolist()
                      for arm in ("base", "texture", "center")}
    save_record(a.output, record)


if __name__ == "__main__":
    main()
