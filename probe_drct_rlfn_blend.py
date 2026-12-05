"""Screen a fixed horizontal-flip RLFN branch on cached DIV2K training crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import image, inner_y, source_ids
from region_pilot import digest, load_model
from rlfn_ntire import RLFNNTIRE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("stream", "cache", "lr_images", "rlfn", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("choose a new output")
    manifest = json.loads((a.cache / "manifest.json").read_text())
    for name, expected in manifest["stream_sha256"].items():
        if digest(a.stream / name) != expected:
            raise ValueError(name)
    if digest(a.cache / "single.npy") != manifest["target_sha256"]["single"]:
        raise ValueError("single.npy checksum mismatch")
    meta = json.loads((a.stream / "stream.json").read_text())
    if (meta["batch"], meta["patch"], manifest["steps"]) != (4, 32, 24):
        raise ValueError("expected 96 cached predictions on 32x32 crops")
    lr, hr = [np.load(a.stream / n, mmap_mode="r")[:24] for n in ("lr.npy", "hr.npy")]
    ids = source_ids(meta, a.lr_images, lr)
    excluded = set(ids[:64])
    hold = []
    for i in range(64, 96):
        if ids[i] not in excluded:
            hold.append(i)
            excluded.add(ids[i])
    if not hold:
        raise ValueError("empty source-disjoint holdout")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=2)
    model = load_model(RLFNNTIRE(), a.rlfn)
    base = np.load(a.cache / "single.npy", mmap_mode="r").reshape(-1, 3, 128, 128)
    fast = []
    for batch in lr:
        flipped = np.ascontiguousarray(batch[..., ::-1], dtype=np.float32) / 255
        fast.append(model(ms.Tensor(flipped)).asnumpy()[..., ::-1])
    fast = np.concatenate(fast)
    hr = hr.reshape(-1, 3, 128, 128)
    direction = inner_y(fast[:64] - base[:64])
    target = inner_y(hr[:64].astype(np.float32) / 255 - base[:64])
    # Normalize by the baseline MSE per crop with a one-gray-level floor.
    # This keeps the hardest and nearly constant training crops from dominating.
    scale = np.maximum(np.mean(target**2, axis=(1, 2)), 1 / 255**2)
    numerator = np.sum(np.mean(target * direction, axis=(1, 2)) / scale)
    denominator = np.sum(np.mean(direction**2, axis=(1, 2)) / scale)
    alpha = float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.0
    rows = []
    for i in hold:
        ref = Image.fromarray(hr[i].transpose(1, 2, 0))
        blend = base[i] + alpha * (fast[i] - base[i])
        rows.append({key: list(map(float, metrics(ref, image(output))))
                     for key, output in (("drct", base[i]), ("rlfn", fast[i]), ("blend", blend))})
    record = {"platform": "CPU", "mindspore": ms.__version__, "manifest": manifest,
              "rlfn_sha256": digest(a.rlfn), "trained_alpha": alpha, "fit_count": 64,
              "source_ids": ids, "hold_indices": hold, "psnr_ssim": rows,
              "gate": {"min_mean_psnr_gain": 0.01, "strict_majority_psnr_wins": True,
                       "min_mean_ssim_gain": 0}}
    save_record(a.output, record)
    print(f"alpha={alpha:.6f}, held-out sources={len(hold)}")


if __name__ == "__main__":
    main()
