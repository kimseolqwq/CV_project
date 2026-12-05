"""Fit two width-pruned DRCT-L networks on training activations and evaluate fixed validation crops."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from finetune_drct import CONFIRM, FIVE_POSITIONS
from pilot_drct_head import SIDE, crop, save_record, score
from region_pilot import load_model


# Chosen by MAC count alone to match the one-group deletion at an LR side of 64.
WIDTHS = (256, 304, 368, 208, 224)
TRAIN = tuple(range(7, 800, 25))


def collect(model, data, mask):
    stats = {}
    hooks = []

    def observer(key):
        def record(_name, _inputs, output):
            # A fixed 12x12 lattice of tokens per training crop limits calibration cost.
            x = output.asnumpy()[0, 1::4, 1::4].reshape(-1, output.shape[-1]).astype(np.float64)
            if key not in stats:
                stats[key] = [0, np.zeros(x.shape[1]), np.zeros((x.shape[1], x.shape[1]))]
            moment = stats[key]
            moment[0] += len(x)
            moment[1] += x.sum(axis=0)
            moment[2] += x.T @ x
        return record

    for g, layer in enumerate(model.layers):
        for b, block in enumerate(layer.blocks):
            hooks.append(block.act.register_forward_hook(observer((g, b))))
    try:
        for n in TRAIN:
            low, _ = crop(data, "train", n)
            model(ms.Tensor(np.ascontiguousarray(low)), mask).asnumpy()
    finally:
        for hook in hooks:
            hook.remove()
    return stats


def build(teacher, stats, compensate):
    state = dict(teacher.parameters_dict())
    model = DRCTLarge(mlp_widths=WIDTHS)
    for (g, b), (count, total, gram) in stats.items():
        prefix = f"layers.{g}.blocks.{b}."
        first = state[prefix + "fc1.weight"].asnumpy()
        bias = state[prefix + "fc1.bias"].asnumpy()
        second = state[prefix + "fc2.weight"].asnumpy().astype(np.float64)
        offset = state[prefix + "fc2.bias"].asnumpy().astype(np.float64)
        mean = total / count
        covariance = gram / count - np.outer(mean, mean)
        importance = covariance.diagonal() * (second**2).sum(axis=0)
        keep = np.sort(np.argsort(importance, kind="stable")[-WIDTHS[b]:])
        drop = np.setdiff1d(np.arange(len(mean)), keep)
        weights = second[:, keep].copy()
        if compensate:
            cov_kk = covariance[np.ix_(keep, keep)].copy()
            ridge = 0.01 * np.trace(cov_kk) / len(keep)
            cov_kk.flat[::len(keep) + 1] += max(ridge, 1e-12)
            # Predict centered removed activations from retained channels, then fold
            # the linear predictor into fc2. Inference executes only the smaller MLP.
            prediction = np.linalg.solve(cov_kk, covariance[np.ix_(keep, drop)])
            weights += second[:, drop] @ prediction.T
        offset += second @ mean - weights @ mean[keep]
        for name, array in (("fc1.weight", first[keep]), ("fc1.bias", bias[keep]),
                            ("fc2.weight", weights), ("fc2.bias", offset)):
            state[prefix + name] = ms.Parameter(ms.Tensor(np.ascontiguousarray(array, dtype=np.float32)))
    missing, extra = ms.load_param_into_net(model, state, strict_load=True)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("teacher", type=Path)
    p.add_argument("depth11", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    mask = ms.Tensor(shifted_mask(SIDE, SIDE))
    teacher = load_model(DRCTLarge(), args.teacher)
    stats = collect(teacher, args.data, mask)
    if len(stats) != 60 or any(count != 144 * len(TRAIN) for count, _, _ in stats.values()):
        raise RuntimeError("Missing calibration tokens")
    models = {"teacher": teacher, "drop_group_4": load_model(DRCTLarge(11), args.depth11)}
    for name, compensate in (("centered", False), ("ridge", True)):
        candidate = build(teacher, stats, compensate)
        path = args.output / f"{name}.ckpt"
        ms.save_checkpoint(candidate, str(path))
        restored = load_model(DRCTLarge(mlp_widths=WIDTHS), path)
        probe, _ = crop(args.data, "train", TRAIN[0])
        probe = ms.Tensor(np.ascontiguousarray(probe))
        np.testing.assert_array_equal(candidate(probe, mask).asnumpy(), restored(probe, mask).asnumpy())
        models[name] = restored
    record = {"device": "CPU", "mindspore": ms.__version__, "mlp_widths": WIDTHS,
              "train_ids": TRAIN, "calibration_positions_per_crop": 144, "ridge_relative": 0.01,
              "validation_ids": CONFIRM, "positions_in_quarters": FIVE_POSITIONS,
              "parameters": {k: sum(p.size for p in m.trainable_params()) for k,m in models.items()},
              "rows": {}}
    for n in CONFIRM:
        rows = []
        for pos in FIVE_POSITIONS:
            low, target = crop(args.data, "valid", n, pos)
            x = ms.Tensor(np.ascontiguousarray(low))
            rows.append({k: score(target, model(x, mask).asnumpy()) for k, model in models.items()})
        record["rows"][n] = rows
        save_record(args.output / "result.json", record)
        print("validation", n, flush=True)
    record["mean"] = {k: np.mean([[row[k] for row in rows] for rows in record["rows"].values()],
                                 axis=(0, 1)).tolist() for k in models}
    save_record(args.output / "result.json", record)
    print(record["mean"], flush=True)


if __name__ == "__main__":
    main()
