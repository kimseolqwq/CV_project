"""Repeat the locked suffix paths with explicit CPU attention on dev crops."""
import inspect
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge
from drct_polyphase_tail import install_polyphase_tail
from pilot_drct_head import save_record
import probe_drct_suffix_ensemble as suffix
from probe_drct_true_rotation_fusion import IDS
from region_pilot import digest, load_model


def centered_pair(root, key):
    with Image.open(root / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png") as image:
        x, y = (image.width - 93) // 2, (image.height - 95) // 2
        box = (x, y, x + 93, y + 95)
        low = np.array(image.crop(box).convert("RGB"))
    with Image.open(root / f"DIV2K_valid_HR/{key}.png") as image:
        high = np.array(image.crop(tuple(4 * v for v in box)).convert("RGB"))
    return low, high, box


def main():
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    root = Path(__file__).resolve().parents[2]
    run = Path(__file__).resolve().parent
    weights = run.parent / "drct-fold-projections"
    checkpoint = weights / "teacher-folded.ckpt"
    kernel = weights / "upsample-interior.npz"
    plan = json.loads((run / "suffix-ensemble-plan.json").read_text())
    if digest(Path(suffix.__file__)) != plan["code_sha256"]:
        raise ValueError("Locked diagnosis source changed")

    scope = vars(suffix).copy()
    source = inspect.getsource(suffix.variants)
    original = "ms.Tensor(shifted_mask(*end.shape[:2])[:, None] < 0)"
    if source.count(original) != 1:
        raise ValueError("Cannot identify the fused mask")
    exec(compile(source.replace(original, "ms.Tensor(shifted_mask(*end.shape[:2]))"),
                 str(Path(__file__)), "exec"), scope)
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), checkpoint), kernel)
    model.set_train(False)
    output = run / "suffix-explicit-cpu-crops.json"
    if output.exists():
        raise FileExistsError(output)
    record = {"device": "CPU", "attention": "explicit", "mindspore": ms.__version__,
              "lr_hw": [95, 93], "code_sha256": digest(Path(__file__)),
              "locked_code_sha256": plan["code_sha256"],
              "weights": {p.name: digest(p) for p in (checkpoint, kernel)}, "rows": {}}
    for i, image_id in enumerate(IDS):
        key = f"{image_id:04d}"
        low, high, box = centered_pair(root / "data/DIV2K", key)
        pred = scope["variants"](model, low, check=(i == 0))
        scores = suffix.quality(high, pred)
        base_y = pred["single"][4:-4, 4:-4].astype(np.float64) @ suffix.Y
        target_y = (high[4:-4, 4:-4].astype(np.float64) / 255) @ suffix.Y
        error = (target_y - base_y).ravel()
        error_power = error @ error
        for name, row in scores.items():
            residual_y = pred[name][4:-4, 4:-4].astype(np.float64) @ suffix.Y - base_y
            correction = residual_y.ravel()
            power = correction @ correction
            alpha = float(np.clip((error @ correction) / power, 0, 1)) if power else 0.
            new_error = error - alpha * correction
            row["float_y_oracle_alpha_0_1"] = alpha
            row["float_y_oracle_delta_psnr"] = float(10 * np.log10(error_power / (new_error @ new_error)))
        record["rows"][key] = {"lr_box_xyxy": box, "scores": scores}
        save_record(output, record)
        print(key, {name: round(row["psnr_ssim"][0] - scores["single"]["psnr_ssim"][0], 5)
                    for name, row in scores.items()}, flush=True)
    bases = np.array([row["scores"]["single"]["psnr_ssim"] for row in record["rows"].values()])
    record["summary"] = {}
    for name in scores:
        rows = [row["scores"][name] for row in record["rows"].values()]
        deltas = np.array([row["psnr_ssim"] for row in rows]) - bases
        record["summary"][name] = {
            "mean_delta_psnr_ssim": deltas.mean(0).tolist(),
            "psnr_wins": int((deltas[:, 0] > 0).sum()),
            "mean_float_y_oracle_delta_psnr": float(np.mean([row["float_y_oracle_delta_psnr"] for row in rows])),
        }
    save_record(output, record)


if __name__ == "__main__":
    main()
