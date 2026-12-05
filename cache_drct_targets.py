"""Cache aligned single- and four-view DRCT-L predictions on a fixed DIV2K training stream."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from region_pilot import digest, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stream", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    args = parser.parse_args()
    meta = json.loads((args.stream / "stream.json").read_text())
    if not 0 < args.steps <= meta["steps"]:
        parser.error("requested steps exceed the available stream")
    if set(meta["source_ids"]) != {f"{n:04d}" for n in range(1, 801)}:
        parser.error("expected the 800 DIV2K training source IDs")
    low = np.load(args.stream / "lr.npy", mmap_mode="r")
    patch = meta["patch"]
    if low.shape != (meta["steps"], meta["batch"], 3, patch, patch) or low.dtype != np.uint8:
        parser.error("unexpected LR stream dimensions or dtype")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    teacher = load_model(DRCTLarge(), args.checkpoint)
    mask = ms.Tensor(shifted_mask(patch, patch))
    args.output.mkdir(parents=True, exist_ok=False)
    shape = (args.steps, meta["batch"], 3, 4 * patch, 4 * patch)
    single, four = [
        np.lib.format.open_memmap(args.output / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)
        for name in ("single", "four")
    ]
    for step in range(args.steps):
        batch = low[step].astype(np.float32) / 255
        total = np.zeros(shape[1:], dtype=np.float32)
        for axes in ((), (2, 3), (3,), (2,)):
            view = np.ascontiguousarray(np.flip(batch, axis=axes))
            prediction = np.flip(teacher(ms.Tensor(view), mask).asnumpy(), axis=axes)
            if not np.isfinite(prediction).all():
                raise ValueError(f"nonfinite model output at batch {step}")
            if not axes:
                single[step] = prediction
            total += prediction
        four[step] = total / 4
    single.flush()
    four.flush()
    manifest = {
        "steps": args.steps, "device": args.device, "mindspore": ms.__version__,
        "teacher_sha256": digest(args.checkpoint),
        "stream_sha256": {name: digest(args.stream / name) for name in ("stream.json", "lr.npy", "hr.npy")},
        "target_sha256": {name: digest(args.output / f"{name}.npy") for name in ("single", "four")},
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
