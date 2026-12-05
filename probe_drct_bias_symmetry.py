"""Fit one interpolation towards flip-symmetric position biases using training-set teacher targets."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, WINDOW, shifted_mask
from pilot_drct_head import save_record
from region_pilot import digest, load_model

Y = np.array([65.481, 128.553, 24.966], np.float64) / 255


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("stream", "cache", "teacher", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    meta = json.loads((a.cache / "manifest.json").read_text())
    if meta["device"] != "CPU" or meta["steps"] != 24 or meta["teacher_sha256"] != digest(a.teacher):
        raise ValueError("expected the 24-batch raw CPU teacher cache")
    for file, sha in meta["stream_sha256"].items():
        if digest(a.stream / file) != sha:
            raise ValueError(file)
    for arm, sha in meta["target_sha256"].items():
        if digest(a.cache / f"{arm}.npy") != sha:
            raise ValueError(arm)
    arrays = [np.load(path, mmap_mode="r") for path in
              (a.stream / "lr.npy", a.stream / "hr.npy", a.cache / "single.npy", a.cache / "four.npy")]
    low, high, single, four = arrays
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    model = load_model(DRCTLarge(), a.teacher)
    side = 2 * WINDOW - 1
    params = []
    for group in model.layers:
        for block in group.blocks:
            param = block.attn.relative_position_bias_table
            raw = param.asnumpy().copy()
            grid = raw.reshape(side, side, -1)
            sym = (grid + grid[::-1] + grid[:, ::-1] + grid[::-1, ::-1]) * 0.25
            params.append((param, raw, sym.reshape(raw.shape) - raw))

    def set_mix(alpha):
        for param, raw, delta in params:
            param.set_data(ms.Tensor(raw + alpha * delta))

    mask = ms.Tensor(shifted_mask(*low.shape[-2:]))

    def forward(step):
        return model(ms.Tensor(low[step].astype(np.float32) / 255), mask).asnumpy()

    def center_y(rgb):
        return rgb[:, :, 4:-4, 4:-4].transpose(0, 2, 3, 1) @ Y

    mismatch = float(np.max(np.abs(forward(0) - single[0])))
    if mismatch > 1e-5:
        raise ValueError(f"cache mismatch {mismatch}")
    probe = 0.1
    set_mix(probe)
    dot = norm = target_energy = 0.0
    for i in range(16):
        delta = center_y(forward(i) - single[i]) / probe
        target = center_y(four[i] - single[i])
        dot += float(np.sum(delta * target))
        norm += float(np.sum(delta**2))
        target_energy += float(np.sum(target**2))
    unconstrained = dot / norm
    alpha = float(np.clip(unconstrained, 0, 0.25))
    set_mix(alpha)
    rows = []
    for i in range(16, 24):
        raw = center_y(single[i])
        fitted = center_y(forward(i))
        target = center_y(four[i])
        hr = center_y(high[i].astype(np.float64) / 255)
        for j in range(low.shape[1]):
            before, after = (np.sum((v[j] - hr[j])**2) for v in (raw, fitted))
            rows.append({"step_index": i, "batch_index": j,
                         "target_sse_before": float(np.sum((raw[j] - target[j])**2)),
                         "target_sse_after": float(np.sum((fitted[j] - target[j])**2)),
                         "hr_psnr_change_db": float(10 * np.log10(before / after))})
    save_record(a.output, {
        "device": "CPU", "teacher_sha256": meta["teacher_sha256"], "stream_sha256": meta["stream_sha256"],
        "fit_patches": 16 * low.shape[1], "holdout_patches": len(rows), "probe_amplitude": probe,
        "allowed_range": [0, 0.25], "unconstrained_alpha": unconstrained, "alpha": alpha,
        "cache_max_float_error": mismatch, "fit_tangent_cosine": dot / np.sqrt(norm * target_energy),
        "holdout_target_sse_ratio": sum(r["target_sse_after"] for r in rows) / sum(r["target_sse_before"] for r in rows),
        "holdout_mean_hr_psnr_change_db": float(np.mean([r["hr_psnr_change_db"] for r in rows])),
        "rows": rows,
    })


if __name__ == "__main__":
    main()
