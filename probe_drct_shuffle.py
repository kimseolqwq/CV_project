"""Test whether phase-specific gains before the final PixelShuffle predict view corrections."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from fit_drct_readout import sample_rows
from pilot_drct_head import body, save_record
from region_pilot import digest, load_model


def gain_design(patches, y, x, weights):
    # Each neighbor is produced by one of four pre-shuffle channels. Sum its
    # contribution to each RGB output before fitting a per-channel scale.
    samples = len(y)
    result = np.zeros((samples, 3, 64, 4), dtype=np.float32)
    data = patches.reshape(samples, 64, 3, 3)
    rows = np.arange(samples)
    for dy in range(3):
        for dx in range(3):
            phase = ((y + dy - 1) % 2) * 2 + (x + dx - 1) % 2
            result[rows, :, :, phase] += data[:, None, :, dy, dx] * weights[None, :, :, dy, dx]
    return result.reshape(samples * 3, 64, 4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stream", "checkpoint", "targets", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit-batches", type=int, required=True)
    p.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    a = p.parse_args()
    manifest = json.loads((a.targets / "manifest.json").read_text())
    if not 0 < a.fit_batches < manifest["steps"]:
        p.error("reserve held-out batches")
    if (
        digest(a.checkpoint) != manifest["teacher_sha256"]
        or digest(a.stream / "lr.npy") != manifest["stream_sha256"]["lr.npy"]
    ):
        p.error("checkpoint or stream mismatch")
    for name, h in manifest["target_sha256"].items():
        if digest(a.targets / f"{name}.npy") != h:
            p.error("target cache checksum mismatch")
    low, single, four = [
        np.load(path, mmap_mode="r")
        for path in (a.stream / "lr.npy", a.targets / "single.npy", a.targets / "four.npy")
    ]
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    net = load_model(DRCTLarge(), a.checkpoint)
    weights = net.conv_last.weight.asnumpy()
    mask = ms.Tensor(shifted_mask(*low.shape[-2:]))
    rng = np.random.default_rng(41)
    fits = {}
    for name, size in (("tied", 64), ("phase", 256)):
        fits[name] = {"gram": np.zeros((size, size)), "cross": np.zeros(size), "held": []}
    a.output.mkdir(parents=True, exist_ok=False)
    for step in range(manifest["steps"]):
        image = low[step].astype(np.float32) / 255.0
        trunk = body(net, image, mask, 12)
        before = net.conv_before_upsample(trunk)
        half = net.upsample[1](net.upsample[0](before))
        features = net.upsample[3](net.upsample[2](half))
        hidden = features.asnumpy()
        b = np.repeat(np.arange(len(hidden)), 512)
        y = rng.integers(4, hidden.shape[2] - 4, size=len(b))
        x = rng.integers(4, hidden.shape[3] - 4, size=len(b))
        patches = sample_rows(hidden, (b, y, x))[:, :-1].astype(np.float32)
        phase = gain_design(patches, y, x, weights)
        residual = (four[step][b, :, y, x] - single[step][b, :, y, x]).ravel()
        for name, design in (("phase", phase.reshape(len(phase), -1)), ("tied", phase.sum(-1))):
            design = design.astype(np.float64)
            if step < a.fit_batches:
                fits[name]["gram"] += design.T @ design
                fits[name]["cross"] += design.T @ residual
            else:
                fits[name]["held"].append((design, residual))
    scores = {}
    for name, state in fits.items():
        gram = state["gram"]
        gram.flat[:: len(gram) + 1] += 0.01 * np.trace(gram) / len(gram)
        gain = np.linalg.solve(gram, state["cross"])
        sse = sum(np.sum((d @ gain - r) ** 2) for d, r in state["held"])
        reference = sum(np.sum(r.astype(np.float64) ** 2) for _, r in state["held"])
        scores[name] = float(sse / reference)
        if name == "phase":
            np.save(a.output / "phase-gain.npy", gain.reshape(64, 4))
            sampled_prediction = phase.reshape(len(phase), 256) @ gain
            # Verify that gains fold into the real convolution before PixelShuffle.
            last = net.upsample[2]
            scale = (1 + gain).astype(np.float32)
            last.weight.set_data(ms.Tensor(last.weight.asnumpy() * scale[:, None, None, None]))
            last.bias.set_data(ms.Tensor(last.bias.asnumpy() * scale))
            updated = net.conv_last(net.upsample[3](last(half))).asnumpy()
            base = net.conv_last(features).asnumpy()
            actual = (updated[b, :, y, x] - base[b, :, y, x]).ravel()
            parity = float(np.max(abs(sampled_prediction - actual)))
            if parity > 0.25 / 255:
                raise ValueError(f"folded gain output mismatch: {parity}")
    record = {
        "device": a.device,
        "teacher_sha256": manifest["teacher_sha256"],
        "fit_patches": a.fit_batches * low.shape[1],
        "heldout_patches": (manifest["steps"] - a.fit_batches) * low.shape[1],
        "heldout_mse_ratio_to_zero": scores,
        "fold_max_abs_error_last_batch": parity,
    }
    save_record(a.output / "probe.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
