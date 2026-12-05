"""Evaluate the three fixed context ablation checkpoints in one process for a single image."""

import argparse
from pathlib import Path
import json

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from evaluate_set14 import metrics
from region_pilot import digest, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "results"):
        p.add_argument(name, type=Path)
    p.add_argument("id", type=int)
    p.add_argument("--full64", action="store_true", help="first path is the validation directory; evaluate three folded full-depth checkpoints")
    a = p.parse_args()
    key = f"{a.id:04d}"
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    data = a.kit if a.full64 else a.kit / "validation"
    with Image.open(data / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png") as im:
        low = np.asarray(im.convert("RGB"))
    h, w = low.shape[:2]
    with Image.open(data / "DIV2K_valid_HR" / f"{key}.png") as im:
        high = im.crop((0, 0, 4 * w, 4 * h)).convert("RGB")
    if a.full64:
        checkpoints = {"original": (12, a.results / "original-folded.ckpt"),
                       "single": (12, a.results / "single/folded.ckpt"),
                       "four": (12, a.results / "four/folded.ckpt")}
    else:
        checkpoints = {"teacher": (12, a.kit / "teacher.ckpt"),
                       "small": (11, a.results / "small/step-96.ckpt"),
                       "wide": (11, a.results / "wide/step-96.ckpt")}
    for arm, (groups, path) in checkpoints.items():
        model = load_model(DRCTLarge(groups, fold_projections=a.full64), path)
        predicted = predict_drct(model, low)
        psnr, ssim = metrics(high, predicted)
        result = {
            "device": "Ascend",
            "groups": groups,
            "fold_projections": a.full64,
            "mindspore": ms.__version__,
            "checkpoint_sha256": digest(path),
            "images": {key: {"psnr": psnr, "ssim": ssim}},
        }
        with (a.results / f"{arm}-{a.id}.json").open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
        del model
    print("IMAGE", key, flush=True)


if __name__ == "__main__":
    main()
