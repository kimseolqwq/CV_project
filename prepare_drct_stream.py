"""Materialize a reproducible sequence of lossless DIV2K random batches for a cloud run."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from finetune_drct import CONFIRM, FIVE_POSITIONS
from pilot_drct_head import DEV, crop
from train_div2k import pairs, random_batch


def write_validation_crops(data, output):
    for n in (*DEV, *CONFIRM):
        for row, col in FIVE_POSITIONS:
            low, high = crop(data, "valid", n, (row, col))
            target = output if (row, col) == (2, 2) else output / f"position-{row}-{col}"
            for array, relative in (
                (low, f"DIV2K_valid_LR_bicubic/X4/{n:04d}x4.png"),
                (high, f"DIV2K_valid_HR/{n:04d}.png"),
            ):
                path = target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                pixels = np.rint(array[0].transpose(1, 2, 0) * 255).astype(np.uint8)
                Image.fromarray(pixels).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--patch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=23)
    a = parser.parse_args()
    if min(a.steps, a.batch, a.patch) <= 0 or a.patch % 16:
        parser.error("invalid stream size")
    files = pairs(a.data, "train")
    a.output.mkdir(parents=True, exist_ok=False)
    arrays = [
        np.lib.format.open_memmap(
            a.output / name,
            mode="w+",
            dtype=np.uint8,
            shape=(a.steps, a.batch, 3, a.patch * scale, a.patch * scale),
        )
        for name, scale in (("lr.npy", 1), ("hr.npy", 4))
    ]
    rng = np.random.default_rng(a.seed)
    for step in range(a.steps):
        for store, tensor in zip(arrays, random_batch(files, rng, a.patch, a.batch)):
            uncompressed = tensor.asnumpy()
            pixels = np.rint(uncompressed * 255).astype(np.uint8)
            if not np.array_equal(pixels.astype(np.float32) / 255, uncompressed):
                raise ValueError("RGB patch round-trip failed")
            store[step] = pixels
    for store in arrays:
        store.flush()
    write_validation_crops(a.data, a.output / "data")
    metadata = {
        "seed": a.seed,
        "patch": a.patch,
        "batch": a.batch,
        "steps": a.steps,
        "source_image_count": len(files),
        "source_ids": [hr.stem for _, hr in files],
        "validation_data": "five fixed 48x48 LR patches per validation image with aligned HR",
    }
    (a.output / "stream.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
