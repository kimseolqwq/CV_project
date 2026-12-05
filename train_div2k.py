"""Train a compact x4 model on DIV2K and score whole validation images."""
import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import nn
from PIL import Image

from evaluate_set14 import metrics
from sr_loss import PixelGradientLoss
from sr_model import MODELS


def pairs(root, split):
    prefix = "DIV2K_" + split
    hr_files = {p.stem: p for p in (root / (prefix + "_HR")).glob("*.png")}
    lr_files = {p.stem[:-2]: p for p in (root / (prefix + "_LR_bicubic") / "X4").glob("*x4.png")}
    allowed = range(1, 801) if split == "train" else range(801, 901)
    if not hr_files or hr_files.keys() != lr_files.keys():
        raise ValueError(f"Missing or unmatched {split} LR/HR pairs in {root}")
    if any(len(k) != 4 or not k.isdecimal() or int(k) not in allowed for k in hr_files):
        raise ValueError(f"Unexpected DIV2K {split} image identifier")
    return [(lr_files[k], hr_files[k]) for k in sorted(hr_files)]


@lru_cache(maxsize=16)
def load_pair(lr_path, hr_path):
    with Image.open(lr_path) as low, Image.open(hr_path) as high:
        w, h = low.size
        if (high.width // 4, high.height // 4) != (w, h):
            raise ValueError(f"Misaligned pair: {hr_path}")
        return np.asarray(low.convert("RGB")), np.asarray(high.convert("RGB").crop((0, 0, 4*w, 4*h)))


def batch_tensor(patches):
    return ms.Tensor(np.ascontiguousarray(np.stack(patches).transpose(0, 3, 1, 2), dtype=np.float32) / 255)


def random_batch(files, rng, size, batch):
    inputs, targets = [], []
    for _ in range(batch):
        low, high = load_pair(*files[rng.integers(len(files))])
        y, x = [rng.integers(dim - size + 1) for dim in low.shape[:2]]
        rotate = rng.integers(4)
        flip = rng.integers(2)
        for img, factor, output in [(low, 1, inputs), (high, 4, targets)]:
            patch = img[y*factor:(y+size)*factor, x*factor:(x+size)*factor]
            patch = np.rot90(patch, rotate)
            output.append(patch[:, ::-1] if flip else patch)
    return batch_tensor(inputs), batch_tensor(targets)


def predict(model, low, tile=96):
    # The 8-block network's receptive-field radius is below 24 LR pixels.
    halo = 24
    h, w = low.shape[:2]
    rgb = np.empty((4*h, 4*w, 3), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            end_y, end_x = min(y+tile, h), min(x+tile, w)
            top, left = max(0, y-halo), max(0, x-halo)
            patch = low[top:min(h,end_y+halo), left:min(w,end_x+halo)]
            sr = model(batch_tensor([patch])).asnumpy()[0].transpose(1, 2, 0)
            core = sr[4*(y-top):4*(end_y-top), 4*(x-left):4*(end_x-left)]
            if not np.isfinite(core).all():
                raise ValueError("Nonfinite prediction")
            rgb[4*y:4*end_y, 4*x:4*end_x] = np.rint(255*np.clip(core, 0, 1)).astype(np.uint8)
    return Image.fromarray(rgb)


def validate(model, files):
    records = []
    for index, (lr_path, hr_path) in enumerate(files, 1):
        low, high = load_pair(lr_path, hr_path)
        ref = Image.fromarray(high)
        bic = Image.fromarray(low).resize(ref.size, Image.Resampling.BICUBIC)
        p, s = metrics(ref, predict(model, low))
        bp, bs = metrics(ref, bic)
        records.append(dict(image=hr_path.stem, psnr_y=p, ssim_y=s, bicubic_psnr_y=bp, bicubic_ssim_y=bs))
        if index % 10 == 0 or index == len(files):
            print(f"Validated {index}/{len(files)} images", flush=True)
    avg = {key: float(np.mean([row[key] for row in records])) for key in records[0] if key != "image"}
    return {"images": records, "mean": avg}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new run directory")
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--patch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--model", choices=MODELS, default="baseline")
    parser.add_argument("--gradient-weight", type=float, default=0.0, help="weight of Sobel L1 on normalized RGB")
    parser.add_argument("--save-every", type=int, default=0, help="save intermediate model weights every N steps")
    args = parser.parse_args()
    if min(args.batch, args.patch, args.steps) < 1:
        parser.error("steps, batch and patch must be positive")
    if not np.isfinite(args.gradient_weight) or args.gradient_weight < 0:
        parser.error("--gradient-weight must be finite and nonnegative")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative")
    train, valid = [pairs(args.data, split) for split in ("train", "valid")]
    args.output.mkdir(parents=True, exist_ok=False)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    ms.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = MODELS[args.model]()
    model.set_train()
    criterion = PixelGradientLoss(args.gradient_weight) if args.gradient_weight else nn.L1Loss()
    optimizer = nn.Adam(model.trainable_params(), learning_rate=2e-4)

    def objective(low, high):
        return criterion(model(low), high)

    grad = ms.value_and_grad(objective, None, optimizer.parameters)
    losses = []
    start = perf_counter()
    for step in range(1, args.steps + 1):
        loss, gradients = grad(*random_batch(train, rng, args.patch, args.batch))
        optimizer(gradients)
        value = float(loss.asnumpy())
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite loss at step {step}")
        losses.append(value)
        if step % 50 == 0 or step == args.steps:
            print(f"Step {step}: mean recent loss {np.mean(losses[-50:]):.5f}", flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            pending = args.output / f".step-{step}.ckpt"
            ms.save_checkpoint(model, str(pending))
            pending.replace(args.output / f"step-{step}.ckpt")

    train_seconds = perf_counter() - start
    path = args.output / "baseline.ckpt"
    ms.save_checkpoint(model, str(path))
    restored = MODELS[args.model]()
    missing, unused = ms.load_param_into_net(restored, ms.load_checkpoint(str(path)), strict_load=True)
    if missing or unused:
        raise ValueError(f"Checkpoint mismatch: {missing}, {unused}")
    restored.set_train(False)
    result = {"model": args.model, "parameters": sum(p.size for p in model.trainable_params()),
              "device": args.device, "mindspore": ms.__version__, "seed": args.seed,
              "train_images": [hr.stem for _, hr in train], "steps": args.steps, "batch": args.batch,
              "lr_patch": args.patch, "learning_rate": 2e-4, "train_seconds": train_seconds,
              "gradient_weight": args.gradient_weight,
              "validation": validate(restored, valid)}
    result["training_loss" if args.gradient_weight else "training_l1"] = losses
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["validation"]["mean"]), flush=True)


if __name__ == "__main__":
    main()
