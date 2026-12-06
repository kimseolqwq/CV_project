"""Lock matched DIV2K training crops for the DRCT-L value-projection experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_hat_l_whole_probe import IDS, digest, image_paths


TRAIN_SEED = 120607
TRAIN_COUNT = 128
CONTEXT = 128
TARGET = 64
WINDOW = 16
SCALE = 4
VALIDATION_IDS = ("0801", "0807", "0808", "0824", "0826", "0827", "0842", "0853", "0860", "0877", "0895", "0896")


def pixel_digest(array):
    return sha256(array.tobytes()).hexdigest()


def crop_pair(data, key, rng):
    lr_path = data / f"DIV2K_train_LR_bicubic/X4/{key}x4.png"
    hr_path = data / f"DIV2K_train_HR/{key}.png"
    margin = (CONTEXT - TARGET) // 2
    with Image.open(lr_path) as low, Image.open(hr_path) as high:
        if tuple(size // SCALE for size in high.size) != low.size or min(low.size) < CONTEXT:
            raise ValueError(f"Unexpected DIV2K training geometry for {key}")
        x, y = (WINDOW * int(rng.integers((size - CONTEXT) // WINDOW + 1)) for size in low.size)
        lr = np.array(low.crop((x, y, x + CONTEXT, y + CONTEXT)).convert("RGB"))
        hr_box = tuple(SCALE * edge for edge in (x + margin, y + margin, x + margin + TARGET, y + margin + TARGET))
        hr = np.array(high.crop(hr_box).convert("RGB"))
    row = {"lr_xy": [x, y], "hr_center_box": list(hr_box), "lr_source_sha256": digest(lr_path),
           "hr_source_sha256": digest(hr_path), "lr_pixel_sha256": pixel_digest(lr), "hr_pixel_sha256": pixel_digest(hr)}
    return lr, hr, row


def prepare(data, output):
    rng = np.random.default_rng(TRAIN_SEED)
    ids = [f"{value:04d}" for value in sorted(rng.choice(np.arange(1, 801), TRAIN_COUNT, replace=False))]
    if set(VALIDATION_IDS) & set(IDS):
        raise ValueError("Teacher screening and student validation overlap")
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "div2k-value-transfer-crops.npz"
    protocol = output / "div2k-value-transfer.json"
    if protocol.exists():
        saved = json.loads(protocol.read_text())
        if (saved["source_sha256"] != digest(Path(__file__)) or saved["train_ids"] != ids
                or not archive.is_file() or digest(archive) != saved["archive_sha256"]):
            raise ValueError("Existing pack differs from the locked inputs")
        return saved

    pairs = [crop_pair(data, key, rng) for key in ids]
    low, high, rows = zip(*pairs)
    validation = {key: {name: digest(data / name) for name in image_paths(key)} for key in VALIDATION_IDS}
    with archive.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, ids=ids, lr=np.stack(low), hr_center=np.stack(high))
    archive.with_suffix(".tmp").replace(archive)
    record = {"source_sha256": digest(Path(__file__)), "archive_sha256": digest(archive), "seed": TRAIN_SEED,
              "train_ids": ids, "train_lr_context": CONTEXT, "train_lr_target": TARGET,
              "training_pairs": dict(zip(ids, rows)), "validation_pairs": validation}
    protocol.with_suffix(".tmp").write_text(json.dumps(record, indent=2) + "\n")
    protocol.with_suffix(".tmp").replace(protocol)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = prepare(args.data, args.output)
    print(f"{len(record['train_ids'])} training sources, {len(record['validation_pairs'])} validation pairs")
    print(record["archive_sha256"])
