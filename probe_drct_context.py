"""Measure how faithfully a 32-pixel training crop represents four-view corrections with context."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from measure_drct_views import transform
from pilot_drct_head import save_record
from probe_drct_orientations import FLIPS
from region_pilot import digest, load_model
from train_div2k import load_pair

Y = np.array([65.481, 128.553, 24.966], dtype=np.float64) / 255


def predict(net, low):
    inputs = [transform(low, False, fy, fx) for fy, fx in FLIPS.values()]
    x = np.ascontiguousarray(np.stack(inputs).transpose(0, 3, 1, 2), dtype=np.float32) / 255
    out = net(ms.Tensor(x), ms.Tensor(shifted_mask(*low.shape[:2]))).asnumpy().transpose(0, 2, 3, 1)
    aligned = [
        transform(rgb, False, fy, fx, inverse=True) for rgb, (fy, fx) in zip(out, FLIPS.values())
    ]
    return aligned[0] @ Y, np.mean(aligned, axis=0) @ Y


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output file")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    net = load_model(DRCTLarge(), a.checkpoint)
    record = {
        "device": a.device,
        "teacher_sha256": digest(a.checkpoint),
        "small_lr": 32,
        "context_lr": 64,
        "hr_borders": [4, 32],
        "rows": {},
    }
    for n in range(13, 800, 100):
        key = f"{n:04d}"
        lr, hr = load_pair(
            a.data / "DIV2K_train_LR_bicubic" / "X4" / f"{key}x4.png",
            a.data / "DIV2K_train_HR" / f"{key}.png",
        )
        h, w = lr.shape[:2]
        y, x = (h - 64) // 2, (w - 64) // 2
        large = lr[y : y + 64, x : x + 64]
        small = large[16:48, 16:48]
        hs = (
            hr[4 * (y + 16) : 4 * (y + 48), 4 * (x + 16) : 4 * (x + 48)].astype(np.float64)
            / 255
            @ Y
        )
        short0, short4 = predict(net, small)
        wide0, wide4 = [v[64:-64, 64:-64] for v in predict(net, large)]
        result = {}
        for border in record["hr_borders"]:
            sl = np.s_[border:-border, border:-border]
            s = (short4 - short0)[sl]
            wcor = (wide4 - wide0)[sl]
            s2 = float(np.sum(s * s))
            w2 = float(np.sum(wcor * wcor))
            if min(s2, w2) <= 0:
                raise ValueError(f"zero-energy correction on {key}")
            diff2 = float(np.sum((s - wcor) ** 2))
            dot = float(np.sum(s * wcor))
            base = wide0[sl] - hs[sl]
            loss0 = float(np.sum(base**2))
            result[str(border)] = {
                "pixels": s.size,
                "short_energy": s2,
                "wide_energy": w2,
                "dot": dot,
                "mismatch_energy": diff2,
                "cosine": dot / np.sqrt(s2 * w2),
                "mismatch_over_zero_prediction": diff2 / w2,
                "wide_true_ensemble_gain_db": float(
                    10 * np.log10(loss0 / np.sum((base + wcor) ** 2))
                ),
                "short_correction_applied_to_wide_gain_db": float(
                    10 * np.log10(loss0 / np.sum((base + s) ** 2))
                ),
            }
        record["rows"][key] = result
        save_record(a.output, record)
        print(key, flush=True)


if __name__ == "__main__":
    main()
