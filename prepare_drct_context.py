"""Rebuild aligned LR context, then transfer only the four-view correction to the original target."""

import argparse
import json
import shutil
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from region_pilot import digest, load_model
from train_div2k import load_pair, pairs


def augment(image, turns, flip):
    image = np.rot90(image, turns)
    return image[:, ::-1] if flip else image


def pack(args):
    meta = json.loads((args.stream / "stream.json").read_text())
    if not 0 < args.steps <= meta["steps"] or args.halo <= 0 or args.halo % 16:
        raise ValueError("specify a positive window-aligned halo and a valid stream prefix")
    files = pairs(args.data, "train")
    if [hr.stem for _, hr in files] != meta["source_ids"]:
        raise ValueError("training source list differs from the recorded stream")
    lows, highs = [np.load(args.stream / n, mmap_mode="r") for n in ("lr.npy", "hr.npy")]
    patch, halo = meta["patch"], args.halo
    size = patch + 2 * halo
    args.output.mkdir(parents=True, exist_ok=False)
    dst = np.lib.format.open_memmap(
        args.output / "lr_context.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(args.steps, meta["batch"], 3, size, size),
    )
    rng = np.random.default_rng(meta["seed"])
    reflected = 0
    for step in range(args.steps):
        for b in range(meta["batch"]):
            low, high = load_pair(*files[rng.integers(len(files))])
            h, w = low.shape[:2]
            y, x = rng.integers(h - patch + 1), rng.integers(w - patch + 1)
            turns, flip = rng.integers(4), rng.integers(2)
            sy, sx = y - halo, x - halo
            endy, endx = y + patch + halo, x + patch + halo
            context = low[max(0, sy) : min(h, endy), max(0, sx) : min(w, endx)]
            if sy < 0 or sx < 0 or endy > h or endx > w:
                reflected += 1
                context = np.pad(
                    context,
                    ((max(0, -sy), max(0, endy - h)), (max(0, -sx), max(0, endx - w)), (0, 0)),
                    mode="reflect",
                )
            context = augment(context, turns, flip).transpose(2, 0, 1)
            target = augment(
                high[4 * y : 4 * (y + patch), 4 * x : 4 * (x + patch)], turns, flip
            ).transpose(2, 0, 1)
            if not np.array_equal(
                context[:, halo:-halo, halo:-halo], lows[step, b]
            ) or not np.array_equal(target, highs[step, b]):
                raise ValueError(f"LR/HR alignment mismatch at {step}/{b}")
            dst[step, b] = context
    dst.flush()
    record = {
        "halo_lr": halo,
        "steps": args.steps,
        "patch_lr": patch,
        "batch": meta["batch"],
        "reflected_contexts": reflected,
        "sha256": digest(args.output / "lr_context.npy"),
        "stream_sha256": {n: digest(args.stream / n) for n in ("stream.json", "lr.npy", "hr.npy")},
    }
    (args.output / "context.json").write_text(json.dumps(record, indent=2) + "\n")


def targets(args):
    ctx = json.loads((args.context / "context.json").read_text())
    src = json.loads((args.reference / "manifest.json").read_text())
    if ctx["steps"] < src["steps"] or ctx["stream_sha256"] != src["stream_sha256"]:
        raise ValueError("reference and context streams do not match")
    if (
        digest(args.context / "lr_context.npy") != ctx["sha256"]
        or digest(args.checkpoint) != src["teacher_sha256"]
    ):
        raise ValueError("context or checkpoint checksum mismatch")
    if (
        src.get("target_definition")
        or digest(args.reference / "single.npy") != src["target_sha256"]["single"]
    ):
        raise ValueError("expected original single-view teacher targets")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    net = load_model(DRCTLarge(), args.checkpoint)
    wide = np.load(args.context / "lr_context.npy", mmap_mode="r")
    small = np.load(args.reference / "single.npy", mmap_mode="r")
    border = 4 * ctx["halo_lr"]
    mask = ms.Tensor(shifted_mask(*wide.shape[-2:]))
    args.output.mkdir(parents=True, exist_ok=False)
    dst = np.lib.format.open_memmap(
        args.output / "four.npy", mode="w+", shape=small.shape, dtype=np.float32
    )
    shutil.copyfile(args.reference / "single.npy", args.output / "single.npy")
    for step in range(src["steps"]):
        low = wide[step].astype(np.float32) / 255
        total = np.zeros_like(small[step])
        for axes in ((), (2, 3), (3,), (2,)):
            view = np.ascontiguousarray(np.flip(low, axis=axes))
            sr = np.flip(net(ms.Tensor(view), mask).asnumpy(), axis=axes)[
                :, :, border:-border, border:-border
            ]
            if not np.isfinite(sr).all():
                raise ValueError(f"nonfinite wide-field prediction at {step}")
            if not axes:
                identity = sr.copy()
            total += sr
        dst[step] = small[step] + (total / 4 - identity)
    dst.flush()
    record = {
        **src,
        "device": args.device,
        "mindspore": ms.__version__,
        "small_target_device": src["device"],
        "target_definition": "small_identity + center(wide_four - wide_identity)",
        "halo_lr": ctx["halo_lr"],
        "context_sha256": ctx["sha256"],
        "target_sha256": {n: digest(args.output / f"{n}.npy") for n in ("single", "four")},
    }
    (args.output / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    a = sub.add_parser("pack")
    for n in ("data", "stream", "output"):
        a.add_argument(n, type=Path)
    a.add_argument("--steps", type=int, required=True)
    a.add_argument("--halo", type=int, default=16)
    a = sub.add_parser("targets")
    for n in ("context", "reference", "checkpoint", "output"):
        a.add_argument(n, type=Path)
    a.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    args = p.parse_args()
    if args.task == "pack":
        pack(args)
    else:
        targets(args)


if __name__ == "__main__":
    main()
