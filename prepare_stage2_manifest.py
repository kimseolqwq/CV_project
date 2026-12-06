"""Lock disjoint DIV2K validation (val12) and confirmation (confirm8) sets for Stage-2 fine-tuning."""

import argparse
import json
from pathlib import Path

from PIL import Image

from pilot_drct_head import save_record
from region_pilot import digest

VAL12_IDS = (
    "0801", "0807", "0808", "0824", "0826", "0827",
    "0842", "0853", "0860", "0877", "0895", "0896",
)
CONFIRM8_IDS = (
    "0804", "0816", "0828", "0840", "0852", "0876", "0888", "0900",
)

FROZEN_ASSETS = {
    "drct-l-ema.ckpt": "c6c4861359a8984d86e78839d07d58df0b3ace8471560045a59595c2e8d2154c",
    "teacher-folded.ckpt": "446812dc9906013e436d4e5caa077a006d6b63e7c76dd1e9542d66d4656ec01c",
    "kit/upsample-interior.npz": "e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538",
}


def inspect_split(div2k_root: Path, ids: tuple[str, ...]) -> dict:
    rows = {}
    for img_id in ids:
        lr_rel = f"DIV2K_valid_LR_bicubic/X4/{img_id}x4.png"
        hr_rel = f"DIV2K_valid_HR/{img_id}.png"
        lr_path = div2k_root / lr_rel
        hr_path = div2k_root / hr_rel
        if not lr_path.is_file():
            raise FileNotFoundError(lr_path)
        if not hr_path.is_file():
            raise FileNotFoundError(hr_path)
        with Image.open(lr_path) as lr_img, Image.open(hr_path) as hr_img:
            if hr_img.size != (4 * lr_img.width, 4 * lr_img.height):
                raise ValueError(f"{img_id}: mismatched sizes LR={lr_img.size}, HR={hr_img.size}")
            lr_hw = [lr_img.height, lr_img.width]
            hr_hw = [hr_img.height, hr_img.width]
        rows[img_id] = {
            "lr_rel": lr_rel,
            "hr_rel": hr_rel,
            "lr_hw": lr_hw,
            "hr_hw": hr_hw,
            "lr_sha256": digest(lr_path),
            "hr_sha256": digest(hr_path),
        }
    return rows


def build_manifest(div2k_root: Path) -> dict:
    if set(VAL12_IDS) & set(CONFIRM8_IDS):
        raise ValueError("val12 and confirm8 must be strictly disjoint")
    if len(VAL12_IDS) != 12 or len(CONFIRM8_IDS) != 8:
        raise ValueError("Unexpected validation split lengths")
    return {
        "schema_version": 1,
        "source_sha256": digest(Path(__file__).resolve()),
        "frozen_assets": FROZEN_ASSETS,
        "val12_ids": list(VAL12_IDS),
        "confirm8_ids": list(CONFIRM8_IDS),
        "val12": inspect_split(div2k_root, VAL12_IDS),
        "confirm8": inspect_split(div2k_root, CONFIRM8_IDS),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("div2k_root", type=Path, help="Path to DIV2K root containing DIV2K_valid_HR and DIV2K_valid_LR_bicubic")
    parser.add_argument("output", type=Path, help="Output manifest JSON path")
    args = parser.parse_args()
    manifest = build_manifest(args.div2k_root)
    save_record(args.output, manifest)
    print(f"Locked {len(manifest['val12'])} val12 + {len(manifest['confirm8'])} confirm8 pairs -> {args.output} ({digest(args.output)})")


if __name__ == "__main__":
    main()
