"""Test a single bicubic back-projection step with and without intermediate uint8 rounding."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix

from drct_l import DRCTLarge, shifted_mask
from finetune_drct import FIVE_POSITIONS
from pilot_drct_head import SIDE, crop, save_record, score
from region_pilot import load_model


def axis_matrix(low_size):
    high_size = 4 * low_size
    centres = 4 * np.arange(low_size) + 1.5
    indices = np.floor(centres[:, None]).astype(int) + np.arange(-7, 9)
    distance = np.abs(indices - centres[:, None]) / 4
    near = 1.5 * distance**3 - 2.5 * distance**2 + 1
    far = -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2
    weights = np.where(distance <= 1, near, np.where(distance < 2, far, 0))
    weights /= weights.sum(axis=1, keepdims=True)
    indices %= 2 * high_size
    indices = np.minimum(indices, 2 * high_size - 1 - indices)
    rows = np.broadcast_to(np.arange(low_size)[:, None], indices.shape)
    return csr_matrix((weights.ravel(), (rows.ravel(), indices.ravel())), shape=(low_size, high_size))


def separable(image, vertical, horizontal, round_intermediate=False):
    h, w, channels = image.shape
    intermediate = vertical @ image.reshape(h, -1)
    if round_intermediate:
        intermediate = np.clip(np.floor(intermediate + 0.5), 0, 255)
    intermediate = intermediate.reshape(vertical.shape[0], w, channels)
    result = horizontal @ intermediate.transpose(1, 0, 2).reshape(w, -1)
    return result.reshape(horizontal.shape[0], vertical.shape[0], channels).transpose(1, 0, 2)


def correct(sr, lr, vertical, horizontal, quantized):
    observation = separable(sr, vertical, horizontal, round_intermediate=quantized)
    residual = lr - observation
    if quantized:
        residual = np.sign(residual) * np.maximum(0, np.abs(residual) - 0.5)
        saturated = ((lr == 0) & (observation <= 0.5)) | ((lr == 255) & (observation >= 254.5))
        residual[saturated] = 0
    back_projection = separable(residual, vertical.T.tocsr(), horizontal.T.tocsr())
    return np.clip(sr + 16 * back_projection, 0, 255)


def check_degradation(root):
    result = {}
    for number in range(7, 183, 25):
        key = f"{number:04d}"
        with Image.open(root / "DIV2K_train_LR_bicubic" / "X4" / f"{key}x4.png") as source:
            lr = np.asarray(source.convert("RGB"))
        h, w = lr.shape[:2]
        with Image.open(root / "DIV2K_train_HR" / f"{key}.png") as source:
            hr = np.asarray(source.convert("RGB"))[:4*h, :4*w]
        vertical, horizontal = axis_matrix(h), axis_matrix(w)
        row = {}
        for name, quantized in (("continuous", False), ("quantized", True)):
            observation = separable(hr, vertical, horizontal, round_intermediate=quantized)
            rounded = np.floor(observation + 0.5) if quantized else np.rint(observation)
            error = np.abs(np.clip(rounded, 0, 255) - lr)
            row[name + "_equal_fraction"] = float(np.mean(error == 0))
            row[name + "_max_abs"] = float(error.max())
        result[key] = row
    return result


def aggregate(rows, depth, method):
    scores = [row[depth][method] for row in rows]
    # An exact flat crop has zero MSE and infinite PSNR. Pool equal-area crops in MSE.
    mse = np.mean([0 if psnr is None else 10**(-psnr / 10) for psnr, _ in scores])
    if mse == 0:
        raise ValueError("All positions had exact reconstruction on this image")
    return [-10 * np.log10(mse), np.mean([ssim for _, ssim in scores])]


def evaluate(models, data, result):
    kernel = axis_matrix(SIDE)
    mask = ms.Tensor(shifted_mask(SIDE, SIDE))
    methods = ("raw", "float", "quantized")
    record = {"validation_ids": list(range(807, 900, 12)), "positions": FIVE_POSITIONS,
              "lr_crop": SIDE, "scored_lr_core": 32, "iterations": 1, "step": 16, "rows": {}}
    for n in record["validation_ids"]:
        rows = []
        for pos in FIVE_POSITIONS:
            low, high = crop(data, "valid", n, pos)
            lr = np.rint(low[0].transpose(1, 2, 0) * 255)
            sample = ms.Tensor(np.ascontiguousarray(low))
            row = {}
            for depth, model in models.items():
                sr = model(sample, mask).asnumpy()
                rgb = np.rint(np.clip(sr[0].transpose(1, 2, 0), 0, 1) * 255)
                scores = {"raw": score(high, sr)}
                for name in methods[1:]:
                    adjusted = correct(rgb, lr, kernel, kernel, quantized=name == "quantized")
                    prediction = np.rint(adjusted).transpose(2, 0, 1)[None] / 255
                    scores[name] = score(high, prediction)
                for metrics in scores.values():
                    if np.isposinf(metrics[0]):
                        metrics[0] = None
                row[depth] = scores
            rows.append(row)
        record["rows"][n] = rows
        save_record(result, record)
    record["per_image"] = {
        n: {d: {m: aggregate(rows, d, m) for m in methods} for d in models}
        for n, rows in record["rows"].items()
    }
    record["mean"] = {
        d: {m: np.mean([r[d][m] for r in record["per_image"].values()], axis=0).tolist()
            for m in methods} for d in models
    }
    record["psnr_aggregation"] = "Mean crop Y MSE per image, then mean image PSNR; null crop PSNR denotes zero MSE"
    save_record(result, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("student", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    save_record(args.output / "forward_check.json", check_degradation(args.data))
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=2)
    models = {"12": load_model(DRCTLarge(), args.full), "11": load_model(DRCTLarge(11), args.student)}
    evaluate(models, args.data, args.output / "crop_results.json")


if __name__ == "__main__":
    main()
