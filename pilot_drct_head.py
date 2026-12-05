"""Calibrate pruned DRCT reconstruction heads on fixed DIV2K patches."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from evaluate_set14 import metrics
from region_pilot import load_model

SIDE = 48
MARGIN = 8
FIT = tuple(range(9, 800, 33))
DEV = tuple(range(803, 900, 12))
HOLD = tuple(range(806, 900, 12))
DROPS = {12: (), 11: (3,), 10: (3, 7)}
MODES = ("hr", "single", "four", "selected", "shuffled")


class Head(nn.Cell):
    def __init__(self, model):
        super().__init__()
        self.pre = model.conv_before_upsample
        self.up = model.upsample
        self.out = model.conv_last
        self.mean = model.mean

    def construct(self, body):
        return self.out(self.up(self.pre(body))) + self.mean


def crop(root, split, number, position=(2, 2)):
    key = f"{number:04d}"
    with Image.open(root / f"DIV2K_{split}_LR_bicubic" / "X4" / f"{key}x4.png") as im:
        row, col = position
        x, y = (im.width - SIDE) * col // 4, (im.height - SIDE) * row // 4
        box = (x, y, x + SIDE, y + SIDE)
        low = np.asarray(im.crop(box).convert("RGB"), np.float32) / 255
    with Image.open(root / f"DIV2K_{split}_HR" / f"{key}.png") as im:
        high = np.asarray(im.crop(tuple(4 * p for p in box)).convert("RGB"), np.float32) / 255
    return low.transpose(2, 0, 1)[None], high.transpose(2, 0, 1)[None]


def body(model, low, mask, depth):
    x = ms.Tensor(np.ascontiguousarray(low))
    shallow = model.conv_first(x - model.mean)
    x = model.patch_norm(shallow.transpose(0, 2, 3, 1))
    for i, group in enumerate(model.layers):
        if i not in DROPS[depth]:
            x = group(x, model.indices, mask)
    return model.conv_after_body(model.norm(x).transpose(0, 3, 1, 2)) + shallow


def core(x):
    k = 4 * MARGIN
    return x[:, :, k:-k, k:-k]


def score(truth, prediction):
    def image(x):
        return Image.fromarray(
            np.rint(np.clip(core(x)[0].transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
        )

    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite prediction")
    return list(metrics(image(truth), image(prediction)))


def average(rows):
    return np.asarray(rows).mean(axis=0).tolist()


def save_record(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sample_target(high, single, four, rng):
    # Compare Y errors in 8x8 LR blocks. Only training targets have access to HR.
    y = np.array([0.299, 0.587, 0.114], np.float32).reshape(1, 3, 1, 1)

    def block_errors(prediction):
        err = ((prediction - high) * y).sum(1)[0] ** 2
        return err.reshape(SIDE // 8, 32, SIDE // 8, 32).mean((1, 3))

    gate = block_errors(four) < block_errors(single)
    shuffled = rng.permutation(gate.ravel()).reshape(gate.shape)

    def target(mask):
        mask = mask.repeat(32, 0).repeat(32, 1)[None, None]
        return np.where(mask, four, single)

    return target(gate), target(shuffled), float(gate.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("CPU", "Ascend"), default="CPU")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    ms.set_seed(13)
    full = load_model(DRCTLarge(), args.checkpoint)
    head = Head(full)
    mask = ms.Tensor(shifted_mask(SIDE, SIDE))
    record = {
        "device": args.device,
        "mindspore": ms.__version__,
        "lr_side": SIDE,
        "scored_lr_side": SIDE - 2 * MARGIN,
        "fit": FIT,
        "development": DEV,
        "holdout": HOLD,
        "depth_rule": "smallest of 10,11 within 0.10 dB of teacher on development; otherwise highest-PSNR student",
        "steps": 96,
        "lr": 1e-5,
        "seed": 13,
        "kd_weight": 0.25,
        "depth_scores": {},
    }
    cached = {}
    for n in DEV:
        low, high = crop(args.data, "valid", n)
        cached[n] = {"high": high}
        for depth in DROPS:
            feat = body(full, low, mask, depth)
            pred = head(feat).asnumpy()
            cached[n][depth] = feat
            record["depth_scores"].setdefault(depth, []).append(score(high, pred))
    depths = {i: average(j) for i, j in record["depth_scores"].items()}
    acceptable = [i for i in (10, 11) if depths[i][0] >= depths[12][0] - 0.10]
    depth = min(acceptable) if acceptable else max((10, 11), key=lambda i: depths[i][0])
    record.update(
        depth=depth,
        depth_means=depths,
        trainable_head_params=sum(p.size for p in head.trainable_params()),
    )
    result = args.output / "result.json"
    save_record(result, record)
    print("Depths", depths, "selected", depth, flush=True)
    for n in HOLD:
        low, high = crop(args.data, "valid", n)
        cached[n] = {"high": high, depth: body(full, low, mask, depth)}
        record.setdefault("holdout_initial", []).append(
            score(high, head(cached[n][depth]).asnumpy())
        )
        record.setdefault("holdout_teacher", []).append(
            score(high, head(body(full, low, mask, 12)).asnumpy())
        )
    train = []
    gate_rng = np.random.default_rng(113)
    for n in FIT:
        low, high = crop(args.data, "train", n)
        feature = body(full, low, mask, depth)
        views = []
        for axes in ((), (2,), (3,), (2, 3)):
            image = np.flip(low, axes)
            views.append(np.flip(head(body(full, image, mask, 12)).asnumpy(), axes))
        four = np.mean(views, axis=0)
        chosen, shuffled, fraction = sample_target(high, views[0], four, gate_rng)
        record.setdefault("train_four_view_fraction", []).append(fraction)
        targets = {
            "hr": high,
            "single": views[0],
            "four": four,
            "selected": chosen,
            "shuffled": shuffled,
        }
        train.append((feature, {k: ms.Tensor(np.ascontiguousarray(v)) for k, v in targets.items()}))
        print("Cached train", n, flush=True)
    initial = {p.name: p.asnumpy().copy() for p in head.trainable_params()}
    record["runs"] = {}
    # Four complete passes over the same data in an identical order for all modes.
    order_rng = np.random.default_rng(13)
    order = np.concatenate([order_rng.permutation(len(train)) for _ in range(4)])
    assert len(order) == record["steps"]
    for mode in MODES:
        for p in head.trainable_params():
            p.set_data(ms.Tensor(initial[p.name]))
        optimizer = nn.Adam(head.trainable_params(), learning_rate=record["lr"])

        def loss_fn(feature, high, target, use_distillation=(mode != "hr")):
            out = core(head(feature))
            loss = ops.mean(ops.abs(out - core(high)))
            if use_distillation:
                loss = loss + record["kd_weight"] * ops.mean(ops.abs(out - core(target)))
            return loss

        grad = ms.value_and_grad(loss_fn, None, optimizer.parameters)
        best = -np.inf
        history = []
        for step, idx in enumerate(order, 1):
            feature, targets = train[idx]
            loss, grads = grad(feature, targets["hr"], targets[mode])
            if not np.isfinite(float(loss.asnumpy())):
                raise ValueError("Nonfinite loss")
            optimizer(grads)
            if step % len(train) == 0:
                dev = average(
                    [score(cached[n]["high"], head(cached[n][depth]).asnumpy()) for n in DEV]
                )
                history.append([step, *dev])
                if dev[0] > best:
                    best = dev[0]
                    best_step = step
                    best_weights = [p.asnumpy().copy() for p in head.trainable_params()]
        for p, w in zip(head.trainable_params(), best_weights):
            p.set_data(ms.Tensor(w))
        held = [score(cached[n]["high"], head(cached[n][depth]).asnumpy()) for n in HOLD]
        ms.save_checkpoint(head, str(args.output / (mode + "-head.ckpt")))
        record["runs"][mode] = {
            "history": history,
            "chosen_step": best_step,
            "holdout": held,
            "mean": average(held),
        }
        save_record(result, record)
        print(mode, average(held), flush=True)


if __name__ == "__main__":
    main()
