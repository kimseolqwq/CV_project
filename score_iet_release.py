"""Rescore the IET authors' released classical x4 PNGs against local project references."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluate_set14 import metrics


def thumbnail(image):
    return np.asarray(image.convert("RGB").resize((16, 16), Image.Resampling.BOX), dtype=np.float64)


def evaluate(archive, data, dataset, count):
    root = data / dataset / "image_SRF_4"
    source_files = [
        name
        for name in archive.namelist()
        if name.startswith("visualization/" + dataset + "/")
        and name.endswith("_IET-SR-x4-classical.png")
    ]
    lr_files = sorted(root.glob("*_LR.png"))
    if len(source_files) != count or len(lr_files) != count:
        raise ValueError(
            f"{dataset}: expected {count} pairs, have {len(source_files)} released and {len(lr_files)} local"
        )
    # Match visual identity using only LR thumbnails; no HR/score enters matching.
    local = []
    for path in lr_files:
        with Image.open(path) as image:
            local.append(thumbnail(image))
    local = np.stack(local)
    records = []
    matched = set()
    for name in sorted(source_files):
        with Image.open(io.BytesIO(archive.read(name))) as im:
            sr = im.convert("RGB")
        differences = np.mean(np.abs(local - thumbnail(sr)), axis=(1, 2, 3))
        first, second = np.argsort(differences)[:2]
        if first in matched or differences[first] >= 0.5 * differences[second]:
            raise ValueError(
                f"ambiguous LR identity: {dataset} {name}, distances {differences[[first, second]]}"
            )
        matched.add(first)
        lr_path = lr_files[first]
        hr_path = lr_path.with_name(lr_path.name.replace("_LR.png", "_HR.png"))
        with Image.open(hr_path) as im:
            p, s = metrics(im.convert("RGB"), sr)
        records.append(
            {
                "source": name,
                "local_reference": hr_path.name,
                "psnr": p,
                "ssim": s,
                "lr_match_mae": differences[first],
                "next_match_mae": differences[second],
            }
        )
    return {
        "images": records,
        "mean": np.mean([[r["psnr"], r["ssim"]] for r in records], axis=0).tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("use a new output")
    with args.archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = {
        "method": "IET classical x4, authors' released PNGs",
        "sha256": digest,
        "source": "https://drive.google.com/drive/folders/1qS8iY-sBZbikDOnDaWNFQehnB99D67rV",
        "protocol": "project metrics(), 8-bit RGB to Y, shave 4 HR pixels; strict dimensions",
        "datasets": {},
    }
    with ZipFile(args.archive) as archive:
        for dataset, count in (("Set14", 14), ("BSD100", 100), ("Urban100", 100)):
            result["datasets"][dataset] = evaluate(archive, args.data, dataset, count)
            print(dataset, result["datasets"][dataset]["mean"], flush=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
