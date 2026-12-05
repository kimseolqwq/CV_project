"""Select one removable group on DIV2K train crops and test the locked choice on larger validation crops."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import load_model


def get_crop(root, split, image_id, side):
    key = f"{image_id:04d}"
    with Image.open(root / f"DIV2K_{split}_LR_bicubic" / "X4" / f"{key}x4.png") as image:
        x, y = (image.width - side) // 2, (image.height - side) // 2
        box = (x, y, x + side, y + side)
        low = np.asarray(image.crop(box).convert("RGB"), dtype=np.float32) / 255
    with Image.open(root / f"DIV2K_{split}_HR" / f"{key}.png") as image:
        high = image.crop(tuple(4 * v for v in box)).convert("RGB")
    return ms.Tensor(np.ascontiguousarray(low.transpose(2, 0, 1)[None])), high


def run_cases(model, low, high, skip_indices):
    side = low.shape[-1]
    mask = ms.Tensor(shifted_mask(side, side))
    shallow = model.conv_first(low - model.mean)
    activations = [model.patch_norm(shallow.transpose(0, 2, 3, 1))]
    for group in model.layers:
        activations.append(group(activations[-1], model.indices, mask))
    scores = {}
    for skip in (None, *skip_indices):
        if skip is None:
            x = activations[-1]
        else:
            x = activations[skip]
            for j in range(skip + 1, len(model.layers)):
                x = model.layers[j](x, model.indices, mask)
        body = model.conv_after_body(model.norm(x).transpose(0, 3, 1, 2)) + shallow
        out = (
            model.conv_last(model.upsample(model.conv_before_upsample(body))) + model.mean
        ).asnumpy()
        if not np.isfinite(out).all():
            raise ValueError("nonfinite prediction")
        pred = Image.fromarray(
            np.rint(np.clip(out[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        )
        box = (32, 32, 4 * side - 32, 4 * side - 32)
        scores["full" if skip is None else str(skip + 1)] = list(
            metrics(high.crop(box), pred.crop(box))
        )
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=("Ascend", "CPU"), default="CPU")
    args = p.parse_args()
    if args.output.exists():
        p.error("output exists")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    model = load_model(DRCTLarge(), args.checkpoint)
    train = list(range(17, 800, 100))
    valid = list(range(810, 901, 12))
    record = {
        "device": args.device,
        "mindspore": ms.__version__,
        "selection_ids": train,
        "evaluation_ids": valid,
        "selection_lr_input": 48,
        "evaluation_lr_input": 64,
        "lr_context": 8,
        "select": {},
        "evaluation": {},
    }
    for n in train:
        low, high = get_crop(args.data, "train", n, 48)
        record["select"][n] = run_cases(model, low, high, range(12))
        save_record(args.output, record)
        print("screen", n, flush=True)

    def mean_cols(table):
        return {
            k: np.mean([v[k] for v in table.values()], axis=0).tolist()
            for k in next(iter(table.values()))
        }

    means = mean_cols(record["select"])
    chosen = max(range(1, 13), key=lambda k: means[str(k)][0])
    record.update(selection_means=means, chosen_group_1based=chosen)
    save_record(args.output, record)
    print("locked", chosen, flush=True)
    for n in valid:
        low, high = get_crop(args.data, "valid", n, 64)
        record["evaluation"][n] = run_cases(model, low, high, sorted({3, chosen - 1}))
        save_record(args.output, record)
        print("eval", n, flush=True)
    record["evaluation_means"] = mean_cols(record["evaluation"])
    save_record(args.output, record)
    print(record["evaluation_means"], flush=True)


if __name__ == "__main__":
    main()
