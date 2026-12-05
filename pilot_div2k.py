"""Train on two fixed DIV2K patches and verify checkpointed inference.
Example: python pilot_div2k.py ../data/DIV2K-pilot ../runs/pilot --device CPU
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn
from PIL import Image

from evaluate_set14 import metrics
from sr_model import CompactSR


def patch_pair(root, split, number, side):
    stem = f"{number:04d}"
    base = f"DIV2K_{split}"
    with Image.open(root / f"{base}_HR" / f"{stem}.png") as hr, Image.open(
        root / f"{base}_LR_bicubic" / "X4" / f"{stem}x4.png"
    ) as lr:
        if (hr.width // 4, hr.height // 4) != lr.size or min(lr.size) < side:
            raise ValueError(f"Invalid x4 alignment or patch size for {stem}: {lr.size}, {hr.size}")
        x, y = (lr.width - side) // 2, (lr.height - side) // 2
        rect = (x, y, x + side, y + side)
        return (lr.convert("RGB").crop(rect),
                hr.convert("RGB").crop(tuple(4 * v for v in rect)))


def tensor(images):
    arr = np.stack([np.asarray(im, dtype=np.float32).transpose(2, 0, 1) for im in images])
    return ms.Tensor(arr / 255.0)


def score(reference, prediction):
    psnr, ssim = metrics(reference, prediction)
    return {"psnr_y_db": float(psnr), "ssim_y": float(ssim)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new directory for this run")
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    ms.set_seed(13)
    pairs = [patch_pair(args.data, "train", n, 16) for n in (1, 2)]
    lr, hr = (tensor(images) for images in zip(*pairs))
    valid_lr, valid_hr = patch_pair(args.data, "valid", 801, 64)
    args.output.mkdir(parents=True, exist_ok=False)
    model = CompactSR()
    model.set_train()
    loss_fn = nn.L1Loss()
    optimizer = nn.Adam(model.trainable_params(), learning_rate=2e-4)

    def loss(x, target):
        return loss_fn(model(x), target)

    grad = ms.value_and_grad(loss, None, optimizer.parameters)
    initial = float(loss(lr, hr).asnumpy())
    trace = []
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        value, grads = grad(lr, hr)
        optimizer(grads)
        value = float(value.asnumpy())
        if not np.isfinite(value):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        if step == 1 or step % 10 == 0 or step == args.steps:
            trace.append({"step": step, "l1_before_update": value})
    final = float(loss(lr, hr).asnumpy())
    seconds = time.perf_counter() - start
    if not np.isfinite(final) or final >= initial:
        raise RuntimeError(f"Fixed-patch L1 did not fall: {initial} -> {final}")

    ckpt = args.output / "baseline.ckpt"
    ms.save_checkpoint(model, str(ckpt))
    model.set_train(False)
    restored = CompactSR()
    missing, unused = ms.load_param_into_net(restored, ms.load_checkpoint(str(ckpt)), strict_load=True)
    if missing or unused:
        raise RuntimeError(f"Checkpoint mismatch: {missing}, {unused}")
    restored.set_train(False)
    x = tensor([valid_lr])
    expected = model(x).asnumpy()
    actual = restored(x).asnumpy()
    if actual.shape != (1, 3, valid_hr.height, valid_hr.width) or not np.isfinite(actual).all():
        raise RuntimeError(f"Invalid x4 output: {actual.shape}")
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
    rgb = np.rint(np.clip(actual[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    prediction = Image.fromarray(rgb)
    prediction.save(args.output / "0801_center_SR.png")
    result = {
        "purpose": "fixed-patch pipeline check", "mindspore": ms.__version__,
        "device": args.device, "machine": platform.machine(), "seed": 13,
        "train_center_patches": ["0001", "0002"], "train_lr_side": 16,
        "validation_center_patch": "0801", "validation_lr_side": 64,
        "steps": args.steps, "learning_rate": 2e-4, "parameters": sum(p.size for p in model.trainable_params()),
        "train_time_s": seconds, "initial_l1": initial, "final_l1": final, "trace": trace,
        "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "max_reload_delta": float(np.max(np.abs(expected - actual))),
        "validation_patch_sr": score(valid_hr, prediction),
        "validation_patch_bicubic": score(valid_hr, valid_lr.resize(valid_hr.size, Image.Resampling.BICUBIC)),
    }
    (args.output / "pilot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS {args.device} | L1 {initial:.6f} -> {final:.6f} | {args.output}")


if __name__ == "__main__":
    main()
