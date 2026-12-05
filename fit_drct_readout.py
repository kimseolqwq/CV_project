"""Fit a four-view or HR residual into the existing final convolution of DRCT-L."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import body, save_record
from region_pilot import digest, load_model


def pre_readout(model, low, mask):
    return model.upsample(model.conv_before_upsample(body(model, low, mask, 12)))


def sample_rows(features, indices):
    # sliding_window_view omits the padding. Index zero is centered on HR pixel one.
    windows = sliding_window_view(features.transpose(0, 2, 3, 1), (3, 3), axis=(1, 2))
    b, y, x = indices
    pixels = windows[b, y - 1, x - 1].reshape(len(b), -1)
    return np.column_stack((pixels, np.ones(len(b))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stream", "checkpoint", "targets", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit-batches", type=int, required=True)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    a = p.parse_args()
    meta = json.loads((a.targets / "manifest.json").read_text())
    if not 1 <= a.fit_batches < meta["steps"]:
        p.error("leave at least one target batch for a held-out residual diagnostic")
    if meta["teacher_sha256"] != digest(a.checkpoint):
        p.error("teacher checkpoint mismatch")
    for name, checksum in meta["stream_sha256"].items():
        if digest(a.stream / name) != checksum:
            p.error(f"training stream mismatch for {name}")
    for name, checksum in meta["target_sha256"].items():
        if digest(a.targets / f"{name}.npy") != checksum:
            p.error(f"teacher prediction mismatch for {name}")
    lr, hr = [np.load(a.stream / f"{name}.npy", mmap_mode="r") for name in ("lr", "hr")]
    single, four = [np.load(a.targets / f"{name}.npy", mmap_mode="r") for name in ("single", "four")]
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    model = load_model(DRCTLarge(), a.checkpoint)
    mask = ms.Tensor(shifted_mask(*lr.shape[-2:]))
    weight = model.conv_last.weight.asnumpy()
    bias = model.conv_last.bias.asnumpy()
    original = np.vstack([weight.reshape(3, -1).T, bias])
    rng = np.random.default_rng(41)
    gram = np.zeros((len(original), len(original)))
    cross = np.zeros((len(original), 6))
    holdout = []
    largest_parity_error = 0.0
    largest_cache_error = 0.0
    worst_mean_parity_error = 0.0
    a.output.mkdir(parents=True, exist_ok=False)
    for step in range(meta["steps"]):
        hidden = pre_readout(model, lr[step].astype(np.float32) / 255, mask)
        native = (model.conv_last(hidden) + model.mean).asnumpy()
        feat = hidden.asnumpy()
        # Sample the same uniformly distributed HR centers for all targets.
        b = np.repeat(np.arange(len(feat)), 512)
        y = rng.integers(4, feat.shape[2] - 4, size=len(b))
        x = rng.integers(4, feat.shape[3] - 4, size=len(b))
        design = sample_rows(feat, (b, y, x))
        baseline = native[b, :, y, x]
        recomputed = design @ original + model.mean.asnumpy().ravel()
        error = float(np.max(abs(recomputed - baseline)))
        largest_parity_error = max(largest_parity_error, error)
        mean_error = float(np.mean(abs(recomputed - baseline)))
        cache_error = float(np.max(abs(single[step][b, :, y, x] - baseline)))
        worst_mean_parity_error = max(worst_mean_parity_error, mean_error)
        largest_cache_error = max(largest_cache_error, cache_error)
        # Allow native convolution accumulation to differ from the float64
        # dot-product by a quarter of an 8-bit level, and 0.01 levels on average.
        if error * 255 > 0.25 or mean_error * 255 > 0.01 or cache_error * 255 > 0.25:
            raise ValueError(f"convolution parity at step {step}: max={error}, mean={mean_error}, cache={cache_error}")
        residual = np.hstack([four[step][b, :, y, x] - baseline,
                              hr[step][b, :, y, x].astype(np.float64) / 255 - baseline])
        if step < a.fit_batches:
            gram += design.T @ design
            cross += design.T @ residual
        else:
            holdout.append((design, residual))
    # Ridge is scaled to the average centered feature energy; leave bias unpenalized.
    variance_sum = gram.diagonal()[:-1].sum() - np.sum(gram[-1, :-1]**2) / gram[-1, -1]
    ridge = 0.01 * variance_sum / (len(original) - 1)
    gram[np.diag_indices_from(gram)] += np.r_[np.full(len(original) - 1, ridge), 0.]
    updates = np.linalg.solve(gram, cross)
    truth = np.vstack([r for _, r in holdout])
    prediction = np.vstack([d @ updates for d, _ in holdout])
    record = {"device": a.device, "teacher_sha256": meta["teacher_sha256"],
              "fit_patches": a.fit_batches * lr.shape[1], "heldout_patches": (meta["steps"] - a.fit_batches) * lr.shape[1],
              "pixels_per_patch": 512, "ridge": ridge, "max_abs_parity_error": largest_parity_error,
              "worst_batch_mean_abs_parity_error": worst_mean_parity_error, "max_abs_cache_error": largest_cache_error,
              "heldout_mse_ratio_to_zero_update": {}}
    for name, start in (("four", 0), ("hr", 3)):
        part = slice(start, start + 3)
        fitted = (original + updates[:, part]).astype(np.float32)
        np.savez(a.output / f"{name}.npz", weight=fitted[:-1].T.reshape(weight.shape), bias=fitted[-1])
        record["heldout_mse_ratio_to_zero_update"][name] = float(
            np.mean((prediction[:, part] - truth[:, part])**2) / np.mean(truth[:, part]**2))
    save_record(a.output / "fit.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
