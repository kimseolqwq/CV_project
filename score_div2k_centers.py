"""Score one compact-model checkpoint on a fixed central region of each DIV2K validation image."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from evaluate_set14 import metrics
from sr_model import MODELS
from train_div2k import batch_tensor, pairs


# Read surrounding LR context so that cropping does not introduce new network boundaries.
SIDE = 64
HALO = 24


def center_pair(low_path, high_path):
    with Image.open(low_path) as low, Image.open(high_path) as high:
        if min(low.size) < SIDE + 2 * HALO or high.size != (4 * low.width, 4 * low.height):
            raise ValueError(f"Cannot score the fixed central region in {high_path}")
        x, y = (low.width - SIDE) // 2, (low.height - SIDE) // 2
        context = (x - HALO, y - HALO, x + SIDE + HALO, y + SIDE + HALO)
        patch = np.asarray(low.crop(context).convert("RGB"))
        target = high.crop((4*x, 4*y, 4*(x+SIDE), 4*(y+SIDE))).convert("RGB")
    return patch, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="baseline")
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output file already exists")
    samples = pairs(args.data, "valid")
    if [hr.stem for _, hr in samples] != [f"{i:04}" for i in range(801, 901)]:
        raise ValueError("Expected all 100 DIV2K validation images")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    model = MODELS[args.model]()
    with args.checkpoint.open("rb") as f:
        checkpoint_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    missing, extra = ms.load_param_into_net(model, ms.load_checkpoint(str(args.checkpoint)), strict_load=True)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    start, stop = 4 * HALO, 4 * (HALO + SIDE)
    rows = []
    for low, high in samples:
        lr, ref = center_pair(low, high)
        sr = model(batch_tensor([lr])).asnumpy()[0, :, start:stop, start:stop].transpose(1, 2, 0)
        if not np.isfinite(sr).all():
            raise ValueError(f"Nonfinite prediction for {high.stem}")
        rgb = Image.fromarray(np.rint(255*np.clip(sr, 0, 1)).astype(np.uint8))
        psnr, ssim = metrics(ref, rgb)
        rows.append({"image": high.stem, "psnr_y": float(psnr), "ssim_y": float(ssim)})
    result = {"checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_sha256,
              "model": args.model, "lr_side": SIDE, "lr_halo": HALO,
              "images": rows, "mean": {key: float(np.mean([r[key] for r in rows])) for key in ("psnr_y", "ssim_y")}}
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(args.checkpoint.name, result["mean"], flush=True)


if __name__ == "__main__":
    main()
