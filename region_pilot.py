"""Fixed 64x64 DIV2K development pilot for choosing one x4 refinement region."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from evaluate_set14 import luminance, metrics
from sr_model import CompactSR
from train_div2k import pairs, predict

# Coordinates are (top, left, bottom, right) in the 64x64 LR input.
REGIONS = {
    "top": ((0, 0, 32, 64), (0, 0, 48, 64)),
    "bottom": ((32, 0, 64, 64), (16, 0, 64, 64)),
    "left": ((0, 0, 64, 32), (0, 0, 64, 48)),
    "right": ((0, 32, 64, 64), (0, 16, 64, 64)),
}
FEATURES = ("mean_abs_gradient", "mean_abs_laplacian", "brightness_std",
            "compact_minus_bicubic_abs", "cycle_error_abs")
TRAIN = range(1, 752, 50)
VALID = range(801, 892, 6)


def crop(arr, box, scale=1):
    y, x, bottom, right = box
    return arr[scale*y:scale*bottom, scale*x:scale*right]


def center(lr_path, hr_path):
    with Image.open(lr_path) as low, Image.open(hr_path) as high:
        if min(low.size) < 64 or any(b // 4 != a for a, b in zip(low.size, high.size)):
            raise ValueError(f"Invalid pair {hr_path}")
        x, y = (low.width - 64) // 2, (low.height - 64) // 2
        box = (x, y, x+64, y+64)
        lr = low.crop(box).convert("RGB")
        hr = high.crop(tuple(4*v for v in box)).convert("RGB")
    return lr, hr


def descriptors(lr, fast):
    y = luminance(lr)
    gy, gx = np.gradient(y)
    padded = np.pad(y, 1, mode="reflect")
    lap = padded[2:, 1:-1] + padded[:-2, 1:-1] + padded[1:-1, 2:] + padded[1:-1, :-2] - 4*y
    bic = luminance(lr.resize(fast.size, Image.Resampling.BICUBIC))
    disagreement = np.abs(luminance(fast) - bic)
    cycle = np.abs(luminance(fast.resize(lr.size, Image.Resampling.BICUBIC)) - y)
    rows = []
    for core, _ in REGIONS.values():
        rows.append([crop(np.abs(gx)+np.abs(gy), core).mean(), crop(np.abs(lap), core).mean(),
                     crop(y, core).std(), crop(disagreement, core, 4).mean(), crop(cycle, core).mean()])
    return np.array(rows)


def refine(heavy, low, fast, region):
    core, context = REGIONS[region]
    detail = np.asarray(predict_drct(heavy, crop(low, context)))
    cy, cx = context[:2]
    local = (core[0]-cy, core[1]-cx, core[2]-cy, core[3]-cx)
    canvas = np.array(fast)
    crop(canvas, core, 4)[:] = crop(detail, local, 4)
    return Image.fromarray(canvas)


def measure(hr, sr):
    p, s = metrics(hr, sr)
    if not np.isfinite((p, s)).all():
        raise ValueError("Invalid reconstruction score")
    return {"psnr_y": float(p), "ssim_y": float(s)}


def collect(lr, hr, fast_net, heavy):
    low = np.asarray(lr)
    fast = predict(fast_net, low)
    target = luminance(hr)
    fast_sq = (luminance(fast)-target)**2
    features = descriptors(lr, fast)
    options = {}
    for i, region in enumerate(REGIONS):
        sr = refine(heavy, low, fast, region)
        error = (luminance(sr)-target)**2
        band = error[124:132, 4:-4] if region in ("top", "bottom") else error[4:-4, 124:132]
        options[region] = {**measure(hr, sr), "seam_mse_y": float(band.mean()),
                           "mse_reduction": float((fast_sq-error)[4:-4, 4:-4].mean()),
                           "features": features[i].tolist()}
    return {"compact": measure(hr, fast), "dense_drct": measure(hr, predict_drct(heavy, low)),
            "options": options}


def load_model(model, path):
    missing, unused = ms.load_param_into_net(model, ms.load_checkpoint(str(path)), strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch for {path}")
    model.set_train(False)
    return model


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "compact", "drct", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    args = parser.parse_args()
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    light, heavy = load_model(CompactSR(), args.compact), load_model(DRCTLarge(), args.drct)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"compact_sha256": digest(args.compact), "drct_sha256": digest(args.drct),
              "device": args.device, "mindspore": ms.__version__, "features": list(FEATURES),
              "implementation_sha256": digest(Path(__file__))}
    config_file = args.output/"config.json"
    if config_file.exists():
        if json.loads(config_file.read_text()) != config:
            raise ValueError("Use a new output directory for a different configuration")
    else:
        with config_file.open("x") as f:
            json.dump(config, f, indent=2)
    for split, ids in [("train", TRAIN), ("valid", VALID)]:
        files = {int(high.stem): (low, high) for low, high in pairs(args.data, split)}
        for idx in ids:
            low, high = files[idx]
            path = args.output/f"{idx:04}.json"
            inputs = {"lr_sha256": digest(low), "hr_sha256": digest(high)}
            if path.exists():
                saved = json.loads(path.read_text())
                if saved["inputs"] != inputs or saved["image"] != idx or saved["split"] != split:
                    raise ValueError(f"Stale results for {idx}")
                continue
            result = collect(*center(low, high), light, heavy)
            record = {"image": idx, "split": split, "inputs": inputs, **result}
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
            pending.replace(path)
            print(f"{split} {idx:04} complete", flush=True)


if __name__ == "__main__":
    main()
