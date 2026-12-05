"""Fit signed luminance corrections on cached ×4 predictions, then test frozen heads on new sources."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops
from PIL import Image

from drct_l import DRCTLarge, predict_drct_float
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import Y, image, source_ids
from region_pilot import digest, load_model
from train_div2k import load_pair

LUMA = Y / Y.sum()
SEED = 29
STEPS = 256
BATCH = 1024
VALID = list(range(801, 897, 6))


def phases(array):
    h, w = array.shape
    return array.reshape(h//4, 4, w//4, 4).transpose(0, 2, 1, 3).reshape(h//4, w//4, 16)


def unphase(grid):
    h, w, _ = grid.shape
    return grid.reshape(h, w, 4, 4).transpose(0, 2, 1, 3).reshape(4*h, 4*w)


def features(low, base):
    # Units are pixel intensity. Subtract the LR center to remove constant offsets.
    lr = low.transpose(1, 2, 0).astype(np.float32) @ LUMA
    anchor = (base.transpose(1, 2, 0) @ LUMA) * 255
    cells = phases(anchor) - lr[..., None]
    pad = np.pad(lr, 1, mode="edge")
    h, w = lr.shape
    neighbors = [pad[y:y+h, x:x+w] - lr for y in range(3) for x in range(3) if (y,x) != (1,1)]
    return np.concatenate((cells, np.stack(neighbors, axis=-1)), axis=-1) / 32


def train_heads(low, high, base, initial_hidden=None):
    xs, ys, weights = [], [], []
    for lr, hr, sr in zip(low, high, base):
        x = features(lr, sr)[1:-1, 1:-1]
        diff = (hr.transpose(1, 2, 0).astype(np.float32) - sr.transpose(1, 2, 0)*255) @ LUMA
        y = phases(diff)[1:-1, 1:-1]
        xs.append(x.reshape(-1, 24))
        ys.append(y.reshape(-1, 16))
        weights.append(np.full((y.shape[0]*y.shape[1], 1), 1/max(float(np.mean(y*y)), 1), np.float32))
    x, y, weight = map(np.concatenate, (xs, ys, weights))
    models = {"linear": nn.Dense(24, 16, weight_init="zeros", bias_init="zeros"),
              "nonlinear": nn.SequentialCell(nn.Dense(24, 32), nn.ReLU(),
                                              nn.Dense(32, 16, weight_init="zeros", bias_init="zeros"))}
    if initial_hidden is not None:
        hidden_weight, hidden_bias = initial_hidden
        models["nonlinear"][0].weight.set_data(ms.Tensor(hidden_weight))
        models["nonlinear"][0].bias.set_data(ms.Tensor(hidden_bias))
    for name, model in models.items():
        optimizer = nn.Adam(model.trainable_params(), learning_rate=0.002)
        def loss_fn(samples, target, w):
            return ops.mean(w * (model(samples) - target)**2)
        grad = ms.value_and_grad(loss_fn, None, optimizer.parameters)
        rng = np.random.default_rng(SEED)
        assert not np.any(model(ms.Tensor(x[:128])).asnumpy())
        for _ in range(STEPS):
            idx = rng.integers(len(x), size=BATCH)
            loss, gs = grad(ms.Tensor(x[idx]), ms.Tensor(y[idx]), ms.Tensor(weight[idx]))
            optimizer(gs)
            if not np.isfinite(float(loss.asnumpy())):
                raise ValueError(name)
        model.set_train(False)
    return models


def scores(low, hr, sr, models, halo=0):
    x = features(low, sr)
    h, w = low.shape[1:]
    pixels = ms.Tensor(x.reshape(-1, 24))
    crop = slice(halo, -halo if halo else None)
    ref = Image.fromarray(hr[:, crop, crop].transpose(1, 2, 0))
    def evaluate(arr):
        return list(map(float, metrics(ref, image(arr[:, crop, crop]))))
    result = {"base": evaluate(sr)}
    for name, model in models.items():
        correction = unphase(model(pixels).asnumpy().reshape(h, w, 16)) / 255
        result[name] = evaluate(sr + correction[None])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("stream", "cache", "data", "folded", "fold_profile", "weights", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if a.output.exists() or a.weights.exists():
        p.error("choose unused paths")
    manifest = json.loads((a.cache / "manifest.json").read_text())
    profile = json.loads(a.fold_profile.read_text())
    if digest(a.folded) != profile["folded_sha256"] or manifest["teacher_sha256"] != profile["original_sha256"]:
        raise ValueError("base checkpoint mismatch")
    for f, expected in manifest["stream_sha256"].items():
        if digest(a.stream/f) != expected:
            raise ValueError(f)
    if digest(a.cache/'single.npy') != manifest["target_sha256"]["single"]:
        raise ValueError("cache mismatch")
    lr, hr = [np.load(a.stream/f, mmap_mode="r")[:24] for f in ("lr.npy", "hr.npy")]
    ids = source_ids(json.loads((a.stream/"stream.json").read_text()), a.data/"DIV2K_train_LR_bicubic/X4", lr)
    lr = lr.reshape(-1, 3, 32, 32)
    hr = hr.reshape(-1, 3, 128, 128)
    base = np.load(a.cache/"single.npy", mmap_mode="r").reshape(-1, 3, 128, 128)
    seen = set(ids[:64])
    hold = []
    for i in range(64, len(ids)):
        if ids[i] not in seen:
            hold.append(i)
            seen.add(ids[i])
    if len(hold) != 28 or seen & {f"{i:04d}" for i in VALID}:
        raise ValueError("invalid source split")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    ms.set_seed(SEED)
    models = train_heads(lr[:64], hr[:64], base[:64])
    a.weights.mkdir(parents=True)
    checkpoints = {}
    for name, model in models.items():
        path = a.weights / f"{name}.ckpt"
        ms.save_checkpoint(model, str(path))
        probe = ms.Tensor(features(lr[0], base[0]).reshape(-1, 24))
        prediction = model(probe).asnumpy()
        model = load_model(model, path)
        np.testing.assert_array_equal(prediction, model(probe).asnumpy())
        checkpoints[name] = digest(path)
    rec = {"device":"CPU", "mindspore":ms.__version__, "stream_and_cache":manifest,
           "folded_sha256":profile["folded_sha256"], "checkpoint_sha256":checkpoints,
           "steps":STEPS, "sampled_lr_cells_per_step":BATCH, "seed":SEED, "lr":0.002,
           "fit_source_ids":ids[:64], "hold_indices":hold, "valid_ids":VALID,
           "gate":{"mean_psnr_delta":0.01, "strict_majority":True, "min_mean_ssim_delta":0,
                   "nonlinear_must_beat_linear_mean_psnr":True},
           "parameters":{n:sum(p.size for p in m.trainable_params()) for n,m in models.items()},
           "dense_mac_per_lr_cell":{"linear":24*16,"nonlinear":24*32+32*16},
           "fit":[], "hold":[], "validation":{}}
    for key, indices in (("fit", range(64)), ("hold", hold)):
        for i in indices:
            rec[key].append({"index":i, "source":ids[i], **scores(lr[i],hr[i],base[i],models)})
    save_record(a.output, rec)
    folded = load_model(DRCTLarge(fold_projections=True), a.folded)
    for i in VALID:
        key = f"{i:04d}"
        low, high = load_pair(a.data/"DIV2K_valid_LR_bicubic/X4"/f"{key}x4.png",
                              a.data/"DIV2K_valid_HR"/f"{key}.png")
        y, x = [(s - 96)//2 for s in low.shape[:2]]
        if min(y, x) < 0:
            raise ValueError(key)
        low = low[y:y+96, x:x+96]
        high = high[4*y:4*(y+96), 4*x:4*(x+96)]
        sr = predict_drct_float(folded, low).transpose(2, 0, 1)
        rec["validation"][key] = {"lr_origin_yx":[y,x], **scores(low.transpose(2,0,1),high.transpose(2,0,1),sr,models,64)}
        save_record(a.output, rec)
        print(key, flush=True)


if __name__ == "__main__":
    main()
