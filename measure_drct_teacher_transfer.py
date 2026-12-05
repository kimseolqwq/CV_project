"""Compare the full-image four-view teacher correction with the matched change in two students."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct_float
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model
from train_div2k import load_pair


def luminance(rgb):
    return rgb[4:-4, 4:-4] @ (np.array([65.481, 128.553, 24.966]) / 255)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "students", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--id", type=int, required=True, choices=range(801, 901))
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    key = f"{a.id:04d}"
    data = a.kit / "validation"
    low, hr = load_pair(data / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png",
                        data / "DIV2K_valid_HR" / f"{key}.png")
    high = Image.fromarray(hr)

    def score(rgb):
        pred = Image.fromarray(np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        return list(metrics(high, pred))

    weights = {"teacher": digest(a.kit / "teacher.ckpt")}
    teacher = load_model(DRCTLarge(), a.kit / "teacher.ckpt")
    scores = {}
    for axes in ((), (0, 1), (1,), (0,)):
        pred = np.flip(predict_drct_float(teacher, np.flip(low, axis=axes)), axis=axes)
        if not axes:
            total = pred.copy()
            base = luminance(pred)
            scores["teacher_single"] = score(pred)
        else:
            total += pred
    del teacher
    total *= 0.25
    scores["teacher_four"] = score(total)
    target = luminance(total) - base
    students = {}
    for arm in ("single", "four"):
        path = a.students / arm / "folded.ckpt"
        weights[arm] = digest(path)
        model = load_model(DRCTLarge(fold_projections=True), path)
        rgb = predict_drct_float(model, low)
        scores[arm] = score(rgb)
        students[arm] = luminance(rgb)
        del model
    # Subtracting matched student endpoints isolates the effect of the supervision choice.
    change = students["four"] - students["single"]
    record = {"id": key, "device": a.device, "weights": weights, "scores": scores,
              "dot": float(np.sum(change * target)), "student_energy": float(np.sum(change**2)),
              "teacher_energy": float(np.sum(target**2)), "mismatch_energy": float(np.sum((change - target)**2)),
              "pixels": int(change.size)}
    save_record(a.output, record)
    print("IMAGE", key, flush=True)


if __name__ == "__main__":
    main()
