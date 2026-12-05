"""Compare 64 teacher-only updates using repeated or distinct training crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import Y, image, inner_y, source_ids
from region_pilot import digest, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("stream", "cache", "lr_images", "teacher", "folded", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--expanded-coverage", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new output")
    manifest = json.loads((a.cache / "manifest.json").read_text())
    meta = json.loads((a.stream / "stream.json").read_text())
    for n, h in manifest["stream_sha256"].items():
        if digest(a.stream / n) != h:
            raise ValueError(n)
    for n, h in manifest["target_sha256"].items():
        if digest(a.cache / f"{n}.npy") != h:
            raise ValueError(n)
    if digest(a.teacher) != manifest["teacher_sha256"] or meta["patch"] != 32 or meta["batch"] != 4:
        raise ValueError("unexpected teacher or stream")
    batches = 48 if a.expanded_coverage else 40
    lr, hr = [np.load(a.stream / n, mmap_mode="r")[:batches] for n in ("lr.npy", "hr.npy")]
    ids = source_ids(meta, a.lr_images, lr)
    lr = lr.reshape(-1, 3, 32, 32)
    hr = hr.reshape(-1, 3, 128, 128)
    one, four = [np.load(a.cache / f"{n}.npy", mmap_mode="r").reshape(-1, 3, 128, 128) for n in ("single", "four")]
    # Preserve the previous teacher-only loss calibration on the same 64 training crops.
    rgb = four[:64] - one[:64]
    dy = inner_y(rgb)
    energy = np.mean(dy**2, axis=(1, 2))
    w = 1 / np.maximum(energy, np.median(energy))
    w *= np.mean(rgb[:, :, 4:-4, 4:-4] != 0) / (2 * Y.sum() * np.mean(w * np.mean(abs(dy), axis=(1, 2))))
    fit = []
    for i, e in enumerate(energy):
        if e > 0 and ids[i] not in {ids[j] for j in fit}:
            fit.append(i)
        if len(fit) == 4:
            break
    excluded = set(ids[:128])
    fresh = []
    for i in range(128, 160):
        if ids[i] not in excluded:
            fresh.append(i)
            excluded.add(ids[i])
        if len(fresh) == 16:
            break
    if len(fit) != 4 or len(fresh) != 16:
        raise ValueError("insufficient disjoint sources")
    confirmation = []
    if a.expanded_coverage:
        fit = list(range(64))
        excluded = set(ids[:160])
        for i in range(160, len(ids)):
            if ids[i] not in excluded:
                confirmation.append(i)
                excluded.add(ids[i])
            if len(confirmation) == 16:
                break
        if len(confirmation) != 16:
            raise ValueError("insufficient new confirmation sources")
    ms.set_seed(23)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    indices = fit + fresh + confirmation
    x = lr[indices].astype(np.float32) / 255
    targets = [np.array(four[fit])]
    teacher = load_model(DRCTLarge(), a.teacher)
    mask = ms.Tensor(shifted_mask(32, 32))
    for start in range(len(fit), len(indices), 4):
        views = []
        for axes in ((), (2, 3), (3,), (2,)):
            view = ms.Tensor(np.ascontiguousarray(np.flip(x[start:start+4], axis=axes)))
            views.append(np.flip(teacher(view, mask).asnumpy(), axis=axes))
        targets.append(np.mean(views, axis=0))
    del teacher
    targets = np.concatenate(targets)
    model = load_model(DRCTLarge(fold_projections=True), a.folded)
    mismatch = float(np.max(abs(model(ms.Tensor(x[:4]), mask).asnumpy() - one[fit[:4]])))
    if mismatch > 1e-5:
        raise ValueError(f"wrong folded initialization: {mismatch}")
    optimizer = nn.Adam(model.trainable_params(), learning_rate=1e-6)
    coeff = ms.Tensor(Y.reshape(1, 3, 1, 1))
    def objective(pixels, target, weight):
        delta = (model(pixels, mask) - target)[:, :, 4:-4, 4:-4]
        return weight * ops.mean(ops.sum(delta * coeff, dim=1)**2)
    grad = ms.value_and_grad(objective, None, optimizer.parameters)
    data = {"device": "CPU", "mindspore": ms.__version__, "lr": 1e-6, "batch": 1,
            "seed": 23, "initial_max_error": mismatch, "manifest": manifest, "folded_sha256": digest(a.folded),
            "fit_indices": fit, "fresh_indices": fresh, "source_ids": [ids[i] for i in indices],
            "fit_weights": w[fit].tolist(), "scores": {}, "losses": []}
    if a.expanded_coverage:
        data["confirmation_indices"] = confirmation
        data["confirmation_gate"] = {"min_mean_psnr_gain": 0.01, "min_psnr_wins": 9,
                                     "min_mean_ssim_gain": 0, "teacher_sse_must_decrease": True}
        data["teacher_scores"] = [list(map(float, metrics(Image.fromarray(hr[i].transpose(1, 2, 0)), image(target))))
                                  for i, target in zip(indices, targets)]
    checkpoints = (0, 64) if a.expanded_coverage else (0, 4, 16, 64)
    for step in range(65):
        if step:
            j = (step - 1) % len(fit)
            model.set_train(True)
            loss, gs = grad(ms.Tensor(x[j:j+1]), ms.Tensor(targets[j:j+1]), ms.Tensor(np.float32(w[fit[j]])))
            optimizer(gs)
            value = float(loss.asnumpy())
            if not np.isfinite(value):
                raise ValueError(step)
            data["losses"].append(value)
        if step in checkpoints:
            model.set_train(False)
            rows = []
            for b in range(0, len(indices), 4):
                pred = model(ms.Tensor(x[b:b+4]), mask).asnumpy()
                error = inner_y(pred - targets[b:b+4])
                for j in range(4):
                    gt = Image.fromarray(hr[indices[b+j]].transpose(1, 2, 0))
                    psnr, ssim = metrics(gt, image(pred[j]))
                    rows.append({"psnr": float(psnr), "ssim": float(ssim),
                                 "teacher_sse": float(np.sum(error[j]**2))})
            data["scores"][str(step)] = rows
            save_record(a.output, data)
            print(step, flush=True)


if __name__ == "__main__":
    main()
