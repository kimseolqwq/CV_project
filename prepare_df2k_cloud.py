"""Generate bit-exact MATLAB-compatible bicubic x4 LR PNGs and verify val12/confirm8 manifests."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image

from check_bicubic_consistency import axis_matrix, separable
from region_pilot import digest


def downsample_x4_quantized(hr_rgb: np.ndarray) -> np.ndarray:
    """Apply MATLAB-compatible quantized bicubic x4 downsampling matching DIV2K official LR."""
    h, w = hr_rgb.shape[:2]
    lh, lw = h // 4, w // 4
    if lh == 0 or lw == 0:
        raise ValueError(f"Image too small for x4 downsampling: {hr_rgb.shape[:2]}")
    hr_crop = hr_rgb[: 4 * lh, : 4 * lw]
    v_mat = axis_matrix(lh)
    h_mat = axis_matrix(lw)
    obs = separable(hr_crop, v_mat, h_mat, round_intermediate=True)
    return np.clip(np.floor(obs + 0.5), 0, 255).astype(np.uint8)


def _process_one(task: tuple[str, str, bool]) -> str:
    hr_str, lr_str, overwrite = task
    hr_path = Path(hr_str)
    lr_path = Path(lr_str)
    if lr_path.is_file() and not overwrite:
        return "skipped"
    with Image.open(hr_path) as img:
        hr_rgb = np.asarray(img.convert("RGB"))
    lr_u8 = downsample_x4_quantized(hr_rgb)
    lr_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lr_path.with_name(f".{lr_path.stem}.tmp.png")
    Image.fromarray(lr_u8).save(tmp)
    tmp.replace(lr_path)
    return "generated"


def generate_lr_dir(hr_dir: Path, lr_dir: Path, suffix: str, workers: int, overwrite: bool) -> dict[str, int]:
    hr_files = sorted(hr_dir.glob("*.png"))
    if not hr_files:
        raise FileNotFoundError(f"No PNG files found in {hr_dir}")
    tasks = [(str(p), str(lr_dir / f"{p.stem}{suffix}.png"), overwrite) for p in hr_files]
    counts = {"total": len(tasks), "generated": 0, "skipped": 0}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_process_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futures), 1):
            counts[fut.result()] += 1
            if idx % 200 == 0 or idx == len(tasks):
                print(
                    f"PROGRESS {hr_dir.name}: {idx}/{len(tasks)} "
                    f"(generated={counts['generated']}, skipped={counts['skipped']})",
                    flush=True,
                )
    return counts


def verify_div2k_calibration(hr_path: Path, official_lr_path: Path):
    """Verify bit-exact match (max_abs=0, eq_frac=1.0) against official DIV2K bicubic x4 LR."""
    with Image.open(hr_path) as h_img, Image.open(official_lr_path) as l_img:
        hr = np.asarray(h_img.convert("RGB"))
        ref = np.asarray(l_img.convert("RGB"))
    gen = downsample_x4_quantized(hr)
    if gen.shape != ref.shape:
        raise ValueError(f"Shape mismatch on calibration pair: {gen.shape} != {ref.shape}")
    diff = np.abs(gen.astype(np.int16) - ref.astype(np.int16))
    max_abs = int(diff.max())
    eq_frac = float(np.mean(diff == 0))
    print(f"DIV2K_CALIBRATION {hr_path.name}: max_abs={max_abs} eq_frac={eq_frac:.6f}", flush=True)
    if max_abs != 0 or eq_frac != 1.0:
        raise ValueError(f"Bicubic calibration failed on {hr_path.name}: max_abs={max_abs}, eq_frac={eq_frac}")


def stage_validation_pairs(manifest_path: Path, div2k_root: Path, val_out: Path):
    """Copy or link manifest-verified val12 + confirm8 pairs into prior/val layout."""
    manifest = json.loads(manifest_path.read_text())
    missing = {"val12": [], "confirm8": []}
    staged = 0
    for split in ("val12", "confirm8"):
        for img_id, spec in manifest[split].items():
            src_lr = div2k_root / spec["lr_rel"]
            src_hr = div2k_root / spec["hr_rel"]
            if not (src_lr.is_file() and src_hr.is_file()):
                missing[split].append(img_id)
                continue
            if digest(src_lr) != spec["lr_sha256"] or digest(src_hr) != spec["hr_sha256"]:
                raise ValueError(f"Checksum mismatch for validation ID {img_id}")
            dst_lr = val_out / spec["lr_rel"]
            dst_hr = val_out / spec["hr_rel"]
            dst_lr.parent.mkdir(parents=True, exist_ok=True)
            dst_hr.parent.mkdir(parents=True, exist_ok=True)
            if not dst_lr.exists():
                copy2(src_lr, dst_lr)
            if not dst_hr.exists():
                copy2(src_hr, dst_hr)
            staged += 1
    if missing["val12"] or missing["confirm8"]:
        raise FileNotFoundError(f"Missing validation pairs in {div2k_root}: {missing}")
    print(f"VAL_STAGE_VERIFIED pairs={staged} dst={val_out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", nargs=2, metavar=("HR_DIR", "LR_DIR"), default=[],
                        help="Generate missing x4 LR PNGs in LR_DIR from HR PNGs in HR_DIR")
    parser.add_argument("--suffix", default="x4", help="LR filename suffix before .png (default: x4)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--calibrate-hr", type=Path, default=None, help="Official DIV2K HR image e.g. 0801.png")
    parser.add_argument("--calibrate-lr", type=Path, default=None, help="Official DIV2K LR image e.g. 0801x4.png")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional drct_stage2_val_manifest.json")
    parser.add_argument("--div2k-root", type=Path, default=None, help="DIV2K root for staging val12/confirm8")
    parser.add_argument("--val-out", type=Path, default=None, help="Target prior/val directory")
    args = parser.parse_args()

    if args.calibrate_hr is not None or args.calibrate_lr is not None:
        if args.calibrate_hr is None or args.calibrate_lr is None:
            parser.error("--calibrate-hr and --calibrate-lr must be given together")
        verify_div2k_calibration(args.calibrate_hr, args.calibrate_lr)

    for hr_str, lr_str in args.pair:
        generate_lr_dir(Path(hr_str), Path(lr_str), args.suffix, args.workers, args.overwrite)

    if args.manifest is not None or args.val_out is not None:
        if args.manifest is None or args.div2k_root is None or args.val_out is None:
            parser.error("--manifest, --div2k-root, and --val-out must be given together")
        stage_validation_pairs(args.manifest, args.div2k_root, args.val_out)


if __name__ == "__main__":
    main()
