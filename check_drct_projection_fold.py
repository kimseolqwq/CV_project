"""Compare serialized original/folded DRCT on a deterministic batch of DIV2K training crops."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import save_record
from profile_drct_depth import profile
from region_pilot import digest, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "folded", "lr_array", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--groups", type=int, default=12)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("use a new output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    original = load_model(DRCTLarge(a.groups), a.original)
    folded = load_model(DRCTLarge(a.groups, fold_projections=True), a.folded)
    lr = np.load(a.lr_array, mmap_mode="r")
    mask = ms.Tensor(shifted_mask(*lr.shape[-2:]))
    per_patch = []
    for step in (0, 7, 31, 63):
        for low in lr[step]:
            x = ms.Tensor(low[None].astype(np.float32) / 255)
            y = original(x, mask).asnumpy()
            z = folded(x, mask).asnumpy()
            err = np.abs(y - z)
            if not np.isfinite(err).all():
                raise ValueError("nonfinite output")
            qy, qz = (np.rint(np.clip(t, 0, 1) * 255).astype(np.int16) for t in (y, z))
            per_patch.append({
                "step_index": step, "batch_index": len(per_patch) % lr.shape[1],
                "max_float_error": float(err.max()), "mean_float_error": float(err.mean()),
                "changed_uint8_channels": int(np.count_nonzero(qy != qz)),
                "max_uint8_error": int(np.abs(qy - qz).max()), "channels": int(err.size),
            })
    if max(row["max_float_error"] for row in per_patch) > 1e-5 or any(row["max_uint8_error"] > 1 for row in per_patch):
        raise ValueError("projection fold exceeds the reference FP32 or uint8 tolerance")
    record = {
        "device": "CPU", "mindspore": ms.__version__, "groups": a.groups,
        "original_sha256": digest(a.original), "folded_sha256": digest(a.folded),
        "lr_sha256": digest(a.lr_array), "per_patch": per_patch, "mac_lr_hw": [64, 64],
        "original_profile": profile(a.groups, 64), "folded_profile": profile(a.groups, 64, fold_projections=True),
    }
    save_record(a.output, record)


if __name__ == "__main__":
    main()
