"""Fit low/high-frequency fusion on training crops and confirm on fixed DIV2K validation centers."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from scipy.optimize import lsq_linear

from check_bicubic_consistency import axis_matrix, separable
from drct_l import DRCTLarge, predict_drct_float
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import image, inner_y
from region_pilot import digest, load_model
from rlfn_ntire import RLFNNTIRE
from train_div2k import load_pair


def lowpass(data):
    taps = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    return convolve1d(convolve1d(data, taps, axis=-1, mode="reflect"), taps, axis=-2, mode="reflect")


def fast_prediction(model, lr):
    pixels = np.ascontiguousarray(lr[..., ::-1], dtype=np.float32) / 255
    return model(ms.Tensor(pixels)).asnumpy()[..., ::-1]


def scalar_fit(reference, base, fast):
    d = inner_y((fast - base)[None])
    target = inner_y((reference - base)[None])
    energy = np.sum(d * d)
    return float(np.clip(np.sum(d * target) / energy, 0, 1)) if energy else 0.0


def internal_weight(lr, drct, rlfn):
    kernel = axis_matrix(32)
    coarse = separable(lr, kernel, kernel, round_intermediate=True)
    coarse = np.clip(np.floor(coarse + 0.5), 0, 255).astype(np.uint8)
    base = predict_drct_float(drct, coarse).transpose(2, 0, 1)
    fast = fast_prediction(rlfn, coarse.transpose(2, 0, 1)[None])[0]
    return scalar_fit(lr.transpose(2, 0, 1).astype(np.float32) / 255, base, fast)


def fit(model, lr, hr, base):
    fast = np.concatenate([fast_prediction(model, batch) for batch in lr])
    diff = fast - base
    target = inner_y(hr.reshape(base.shape).astype(np.float32) / 255 - base)
    scale = np.sqrt(np.maximum(np.mean(target**2, axis=(1, 2)), 1 / 255**2))[:, None, None]
    low = lowpass(diff)
    x = np.stack([inner_y(low) / scale, inner_y(diff - low) / scale], axis=-1).reshape(-1, 2)
    y = (target / scale).ravel()
    result = lsq_linear(x, y, bounds=(0, 1))
    if not result.success:
        raise ValueError(result.message)
    direct = (inner_y(diff) / scale).ravel()
    scalar = np.clip(np.dot(direct, y) / np.dot(direct, direct), 0, 1)
    return result.x.tolist(), float(scalar)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("stream", "cache", "data", "rlfn", "folded", "prior", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--internal-calibration", action="store_true",
                   help="test per-image calibration on a separate set of 128x128 validation crops")
    p.add_argument("--resume", action="store_true", help="continue a matching partial evaluation")
    a = p.parse_args()
    if a.output.exists() and not a.resume:
        p.error("choose a new output")
    prior = json.loads(a.prior.read_text())
    manifest = prior["manifest"]
    for n, val in manifest["stream_sha256"].items():
        if digest(a.stream / n) != val:
            raise ValueError(n)
    if (digest(a.rlfn) != prior["rlfn_sha256"] or
            digest(a.cache / "single.npy") != manifest["target_sha256"]["single"]):
        raise ValueError("mismatched RLFN or DRCT predictions")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    rlfn = load_model(RLFNNTIRE(), a.rlfn)
    lr, hr = [np.load(a.stream / n, mmap_mode="r")[:16] for n in ("lr.npy", "hr.npy")]
    base_train = np.load(a.cache / "single.npy", mmap_mode="r")[:16].reshape(-1, 3, 128, 128)
    weights, scalar = fit(rlfn, lr, hr, base_train)
    if abs(scalar - prior["trained_alpha"]) > 1e-6:
        raise ValueError("scalar control fit differs from previous study")
    drct = load_model(DRCTLarge(fold_projections=True), a.folded)
    start = 803 if a.internal_calibration else 802
    side = 128 if a.internal_calibration else 96
    ids = list(range(start, start + 96, 6))
    if set(prior["source_ids"][:64]) & {f"{i:04d}" for i in ids}:
        raise ValueError("overlapping sources")
    record = {"ids": ids, "weights_low_high": weights, "scalar_weight": scalar,
              "crop_lr": side, "halo_lr": 16, "kernel_1d": [1, 4, 6, 4, 1], "kernel_divisor": 16,
              "folded_sha256": digest(a.folded), "prior_sha256": digest(a.prior),
              "mindspore": ms.__version__, "device": "CPU", "rows": {},
              "gate": {"mean_psnr_gain": 0.01, "min_psnr_wins": 9, "min_ssim_gain": 0}}
    if a.resume and a.output.exists():
        previous = json.loads(a.output.read_text())
        completed = previous.pop("rows")
        if previous != {k: v for k, v in record.items() if k != "rows"}:
            raise ValueError("partial evaluation settings differ")
        record["rows"] = completed
    save_record(a.output, record)
    for n in ids:
        key = f"{n:04d}"
        if key in record["rows"]:
            continue
        low, high = load_pair(a.data / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png",
                              a.data / "DIV2K_valid_HR" / f"{key}.png")
        if min(low.shape[:2]) < side:
            raise ValueError(key)
        y, x = [(s - side) // 2 for s in low.shape[:2]]
        low = low[y:y+side, x:x+side]
        gt = Image.fromarray(high[4*(y+16):4*(y+side-16), 4*(x+16):4*(x+side-16)])
        base = predict_drct_float(drct, low).transpose(2, 0, 1)
        fast = fast_prediction(rlfn, low.transpose(2, 0, 1)[None])[0]
        diff = fast - base
        smooth = lowpass(diff)
        band = base + weights[0] * smooth + weights[1] * (diff - smooth)
        row = {"lr_origin_yx": [y, x]}
        outputs = {"base": base, "scalar": base + scalar * diff, "band": band}
        if a.internal_calibration:
            alpha = internal_weight(low, drct, rlfn)
            row["lr_only_alpha"] = alpha
            outputs["internal"] = base + alpha * diff
            # Diagnostic only: fit on the scored HR center to estimate available headroom.
            ref = np.asarray(gt, dtype=np.float32).transpose(2, 0, 1) / 255
            oracle = scalar_fit(ref, base[:, 64:-64, 64:-64], fast[:, 64:-64, 64:-64])
            row["hr_oracle_alpha"] = oracle
            outputs["hr_oracle"] = base + oracle * diff
        for name, out in outputs.items():
            row[name] = list(map(float, metrics(gt, image(out[:, 64:-64, 64:-64]))))
        record["rows"][key] = row
        save_record(a.output, record)
        print(key, flush=True)


if __name__ == "__main__":
    main()
