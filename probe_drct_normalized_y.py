"""Compare three teacher losses on a source-disjoint DIV2K crop holdout, from identical folded weights."""

import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model

Y = np.array([65.481, 128.553, 24.966], dtype=np.float32) / 255
FIT = 16


def source_ids(meta, data, lr):
    side = meta["patch"]
    rng = np.random.default_rng(meta["seed"])
    result = []
    for batch in lr:
        for patch in batch:
            key = meta["source_ids"][rng.integers(len(meta["source_ids"]))]
            with Image.open(data / f"{key}x4.png") as im:
                w, h = im.size
                y, x = rng.integers(h - side + 1), rng.integers(w - side + 1)
                exact = np.asarray(im.convert("RGB").crop((x, y, x + side, y + side)))
            exact = np.rot90(exact, rng.integers(4))
            if rng.integers(2):
                exact = exact[:, ::-1]
            if not np.array_equal(exact.transpose(2, 0, 1), patch):
                raise ValueError(f"stream reconstruction mismatch at {key}")
            result.append(key)
    return result


def inner_y(rgb):
    return rgb[..., 4:-4, 4:-4].transpose(0, 2, 3, 1).astype(np.float64) @ Y


def image(x):
    return Image.fromarray(np.rint(np.clip(x.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8))


def reference_metrics(hr, single, four, hold):
    deltas = []
    for i in hold:
        b, j = divmod(i, 4)
        high = Image.fromarray(hr[b, j].transpose(1, 2, 0))
        one = metrics(high, image(single[b, j]))
        ensemble = metrics(high, image(four[b, j]))
        deltas.append(np.subtract(ensemble, one))
    return {"mean_psnr_ssim_delta": np.mean(deltas, axis=0).tolist(),
            "psnr_ssim_wins": np.sum(np.asarray(deltas) > 0, axis=0).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stream", "cache", "lr_images", "checkpoint", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--isolate-hr", type=Path, metavar="TEACHER", help="compare joint and teacher-only losses on fit and fresh source images")
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    meta = json.loads((a.stream / "stream.json").read_text())
    manifest = json.loads((a.cache / "manifest.json").read_text())
    if (meta["batch"], meta["patch"], manifest["steps"], manifest["device"]) != (4, 32, 24, "CPU"):
        raise ValueError("expected the 24-batch CPU reference cache")
    for n, h in manifest["stream_sha256"].items():
        if digest(a.stream / n) != h:
            raise ValueError(n)
    for n, h in manifest["target_sha256"].items():
        if digest(a.cache / f"{n}.npy") != h:
            raise ValueError(n)
    low, hr, single, four = [np.load(path, mmap_mode="r")[:24] for path in
                             (a.stream / "lr.npy", a.stream / "hr.npy", a.cache / "single.npy", a.cache / "four.npy")]
    ids = source_ids(meta, a.lr_images, low)
    used = set(ids[:FIT * 4])
    hold = []
    for i in range(FIT * 4, len(ids)):
        if ids[i] not in used:
            hold.append(i)
            used.add(ids[i])
    if len(hold) < 16:
        raise ValueError("insufficient unique held-out sources")
    # All calibration statistics come from the first 64 fitting crops.
    rgb_delta = (four[:FIT] - single[:FIT]).reshape(-1, 3, 128, 128)
    y_delta = inner_y(rgb_delta)
    energy = np.mean(y_delta**2, axis=(1, 2))
    floor = float(np.median(energy))
    if floor <= 0:
        raise ValueError("zero normalization floor")
    weights = {"rgb_l1": np.ones(len(energy)), "y_mse": np.ones(len(energy)),
               "normalized_y_mse": 1 / np.maximum(energy, floor)}
    # Match the average initial absolute output gradient of the RGB teacher term.
    reference = np.mean(rgb_delta[:, :, 4:-4, 4:-4] != 0)
    mean_abs_y = np.mean(abs(y_delta), axis=(1, 2))
    for name in ("y_mse", "normalized_y_mse"):
        weights[name] *= reference / (2 * Y.sum() * np.mean(weights[name] * mean_abs_y))

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    mask = ms.Tensor(shifted_mask(32, 32))
    coeff = ms.Tensor(Y.reshape(1, 3, 1, 1))
    fit_indices = list(range(FIT * 4))
    fresh = []
    if a.isolate_hr:
        if digest(a.isolate_hr) != manifest["teacher_sha256"]:
            raise ValueError("fresh reference must use the original teacher")
        low, hr = [np.load(a.stream / n, mmap_mode="r")[:32] for n in ("lr.npy", "hr.npy")]
        ids = source_ids(meta, a.lr_images, low)
        excluded = set(ids[:96])
        for i in range(96, len(ids)):
            if ids[i] not in excluded:
                fresh.append(i)
                excluded.add(ids[i])
            if len(fresh) == 16:
                break
        if len(fresh) != 16:
            raise ValueError("insufficient disjoint confirmation sources")
        teacher_net = load_model(DRCTLarge(), a.isolate_hr)
        extra = []
        for batch in low[24:]:
            pixels = batch.astype(np.float32) / 255
            views = []
            for axes in ((), (2, 3), (3,), (2,)):
                view = ms.Tensor(np.ascontiguousarray(np.flip(pixels, axis=axes)))
                views.append(np.flip(teacher_net(view, mask).asnumpy(), axis=axes))
            extra.append(np.mean(views, axis=0))
        del teacher_net
        four = np.concatenate((four, extra))
        weights = {name: weights["normalized_y_mse"] for name in ("joint", "teacher_only")}

    x = [ms.Tensor(batch.astype(np.float32) / 255) for batch in low]
    def evaluate(model, indices, by_index=False):
        rows = {}
        for b in sorted({i // 4 for i in indices}):
            pred = model(x[b], mask).asnumpy()
            target_error = inner_y(pred - four[b])
            for j in range(4):
                i = 4 * b + j
                if i in indices:
                    scores = metrics(Image.fromarray(hr[b, j].transpose(1, 2, 0)), image(pred[j]))
                    rows[str(i) if by_index else ids[i]] = {"psnr": float(scores[0]), "ssim": float(scores[1]),
                                    "teacher_sse": float(np.sum(target_error[j]**2))}
        return rows

    baseline = load_model(DRCTLarge(fold_projections=True), a.checkpoint)
    mismatch = float(np.max(np.abs(baseline(x[0], mask).asnumpy() - single[0])))
    if mismatch > 1e-5:
        raise ValueError(f"initial student/cache mismatch {mismatch}")
    rows = {"initial": evaluate(baseline, hold)}
    if a.isolate_hr:
        fit_rows = {"initial": evaluate(baseline, fit_indices, by_index=True)}
        fresh_rows = {"initial": evaluate(baseline, fresh)}
    del baseline
    losses = {}
    for name, w in weights.items():
        ms.set_seed(23)
        model = load_model(DRCTLarge(fold_projections=True), a.checkpoint)
        model.set_train(True)
        optimizer = nn.Adam(model.trainable_params(), learning_rate=1e-6)
        def objective(inputs, truth, teacher, weight):
            pred = model(inputs, mask)[:, :, 4:-4, 4:-4]
            target_diff = pred - teacher[:, :, 4:-4, 4:-4]
            if name == "rgb_l1":
                teacher_loss = ops.mean(ops.abs(target_diff))
            else:
                y_error = ops.sum(target_diff * coeff, dim=1)
                teacher_loss = ops.mean(weight * y_error**2)
            if name == "teacher_only":
                return teacher_loss
            return ops.mean(ops.abs(pred - truth[:, :, 4:-4, 4:-4])) + teacher_loss
        grad = ms.value_and_grad(objective, None, optimizer.parameters)
        loss_log = []
        for b in range(FIT):
            loss, grads = grad(x[b], ms.Tensor(hr[b].astype(np.float32) / 255),
                               ms.Tensor(np.array(four[b])), ms.Tensor(w[4*b:4*b+4].astype(np.float32).reshape(4, 1, 1)))
            optimizer(grads)
            value = float(loss.asnumpy())
            if not np.isfinite(value):
                raise ValueError((name, b, value))
            loss_log.append(value)
        model.set_train(False)
        rows[name] = evaluate(model, hold)
        if a.isolate_hr:
            fit_rows[name] = evaluate(model, fit_indices, by_index=True)
            fresh_rows[name] = evaluate(model, fresh)
        losses[name] = loss_log
        print("finished", name, flush=True)
        del grad, optimizer, model

    if a.isolate_hr:
        save_record(a.output, {"device": "CPU", "mindspore": ms.__version__, "folded_sha256": digest(a.checkpoint),
                              "target_manifest": manifest, "seed": 23, "lr": 1e-6, "steps": FIT,
                              "fit_ids": ids[:4*FIT], "hold_indices": hold, "fresh_indices": fresh,
                              "fit": fit_rows, "hold": rows, "fresh": fresh_rows, "losses": losses,
                              "floor_train_median_energy": floor})
        return

    means = {name: {m: float(np.mean([v[m] for v in r.values()])) for m in ("psnr", "ssim", "teacher_sse")}
             for name, r in rows.items()}
    base = means["initial"]
    for name, d in means.items():
        d["psnr_delta"] = d["psnr"] - base["psnr"]
        d["ssim_delta"] = d["ssim"] - base["ssim"]
        d["teacher_sse_ratio"] = d["teacher_sse"] / base["teacher_sse"]
        d["psnr_wins"] = sum(v["psnr"] > rows["initial"][k]["psnr"] for k, v in rows[name].items())
    n = means["normalized_y_mse"]
    promote = (n["psnr_delta"] >= 0.01 and n["psnr_wins"] > len(hold)/2 and n["ssim_delta"] >= 0
               and n["psnr"] > means["rgb_l1"]["psnr"]
               and n["teacher_sse_ratio"] < min(1, means["y_mse"]["teacher_sse_ratio"]))
    save_record(a.output, {"device": "CPU", "mindspore": ms.__version__, "folded_sha256": digest(a.checkpoint),
                           "target_manifest": manifest, "fit_source_ids": ids[:4*FIT],
                           "holdout_indices": hold, "steps_per_arm": FIT, "lr": 1e-6, "seed": 23,
                           "floor_train_median_energy": floor, "initial_cache_max_error": mismatch,
                           "teacher_reference": reference_metrics(hr, single, four, hold),
                           "losses": losses, "means": means, "rows": rows, "promote": promote})


if __name__ == "__main__":
    main()
