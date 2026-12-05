"""Paired short DRCT fine-tuning on DIV2K with a step-zero validation control."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from mindspore import nn, ops

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import DEV, SIDE, crop, save_record, score
from region_pilot import digest, load_model
from train_div2k import pairs, random_batch

CONFIRM = list(range(809, 900, 12))
FIVE_POSITIONS = ((2, 2), (1, 1), (1, 3), (3, 1), (3, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--mlp-widths", type=int, nargs=5, default=None)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--every", type=int, default=24)
    parser.add_argument("--patch", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument(
        "--stream", type=Path, help="precomputed lossless RGB batches from the same DIV2K sampler"
    )
    parser.add_argument("--target-cache", type=Path, help="completed cache from cache_drct_targets.py")
    parser.add_argument("--teacher-views", choices=("single", "four"))
    parser.add_argument("--device", choices=["CPU", "Ascend"], required=True)
    parser.add_argument("--validation-grid", choices=["center", "five"], default="center")
    parser.add_argument("--y-mse-weight", type=float, default=0.0,
                        help="weight of squared studio-range Y error on the unit RGB scale")
    parser.add_argument("--keep-final", action="store_true", help="also export the fixed-budget endpoint")
    a = parser.parse_args()
    if not np.isfinite(a.y_mse_weight) or a.y_mse_weight < 0:
        parser.error("Y MSE weight must be finite and nonnegative")
    if min(a.steps, a.every, a.batch) < 1 or a.patch < 16 or a.patch % 16 or not 0 < a.lr < 1:
        parser.error("invalid training configuration")
    if bool(a.target_cache) != bool(a.teacher_views) or (a.target_cache and not a.stream):
        parser.error("distillation requires --target-cache, --teacher-views and --stream")
    targets = None
    manifest = None
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    ms.set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model = DRCTLarge(a.groups) if a.mlp_widths is None else DRCTLarge(a.groups, mlp_widths=a.mlp_widths)
    model = load_model(model, a.checkpoint)
    if a.stream:
        metadata = json.loads((a.stream / "stream.json").read_text())
        if (
            any(metadata[k] != getattr(a, k) for k in ("batch", "seed", "patch"))
            or a.steps > metadata["steps"]
        ):
            parser.error("patch stream and requested training configuration differ")
        low_patches, high_patches = [
            np.load(a.stream / name, mmap_mode="r", allow_pickle=False)
            for name in ("lr.npy", "hr.npy")
        ]
        for array, factor in ((low_patches, 1), (high_patches, 4)):
            expected = (metadata["steps"], a.batch, 3, a.patch * factor, a.patch * factor)
            if array.shape != expected or array.dtype != np.uint8:
                raise ValueError("invalid patch stream shape or dtype")
        if a.target_cache:
            manifest = json.loads((a.target_cache / "manifest.json").read_text())
            for name in ("stream.json", "lr.npy", "hr.npy"):
                if digest(a.stream / name) != manifest["stream_sha256"][name]:
                    parser.error("cached teacher and training streams differ")
            path = a.target_cache / f"{a.teacher_views}.npy"
            if digest(path) != manifest["target_sha256"][a.teacher_views]:
                parser.error("cached teacher target checksum mismatch")
            targets = np.load(path, mmap_mode="r", allow_pickle=False)
            if (targets.shape != (manifest["steps"], *high_patches.shape[1:])
                    or targets.dtype != np.float32 or a.steps > len(targets)):
                parser.error("teacher targets do not cover the requested batches")
        training_image_count = metadata["source_image_count"]
    else:
        files = pairs(a.data, "train")
        training_image_count = len(files)
    a.output.mkdir(parents=True, exist_ok=False)
    positions = FIVE_POSITIONS if a.validation_grid == "five" else FIVE_POSITIONS[:1]
    val = {}
    for n in (*DEV, *CONFIRM):
        val[n] = []
        for row, col in positions:
            root = a.data
            if a.stream and (row, col) != (2, 2):
                root = root / f"position-{row}-{col}"
            val[n].append(crop(root, "valid", n, (row, col)))
    val_mask = ms.Tensor(shifted_mask(SIDE, SIDE))
    train_mask = ms.Tensor(shifted_mask(a.patch, a.patch))
    optimizer = nn.Adam(model.trainable_params(), learning_rate=a.lr)

    y_coefficients = ms.Tensor(np.array([65.481, 128.553, 24.966], dtype=np.float32).reshape(1, 3, 1, 1) / 255)

    def objective(low, high, *teacher):
        sr = model(low, train_mask)
        error = sr[:, :, 4:-4, 4:-4] - high[:, :, 4:-4, 4:-4]
        loss = ops.mean(ops.abs(error))
        if a.y_mse_weight:
            y_error = ops.sum(error * y_coefficients, dim=1)
            loss = loss + a.y_mse_weight * ops.mean(y_error * y_error)
        if teacher:
            delta = sr[:, :, 4:-4, 4:-4] - teacher[0][:, :, 4:-4, 4:-4]
            loss = loss + ops.mean(ops.abs(delta))
        return loss

    gradient = ms.value_and_grad(objective, None, optimizer.parameters)

    def evaluate(ids):
        model.set_train(False)
        rows = []
        for n in ids:
            patch_scores = []
            for low, high in val[n]:
                prediction = model(ms.Tensor(np.ascontiguousarray(low)), val_mask).asnumpy()
                patch_scores.append(score(high, prediction))
            rows.append(np.mean(patch_scores, axis=0).tolist())
        return rows

    record = {
        "groups": a.groups,
        "mlp_widths": a.mlp_widths,
        "device": a.device,
        "mindspore": ms.__version__,
        "lr": a.lr,
        "patch": a.patch,
        "batch": a.batch,
        "steps": a.steps,
        "seed": a.seed,
        "y_mse_weight": a.y_mse_weight,
        "teacher_views": a.teacher_views,
        "teacher_checkpoint_sha256": manifest["teacher_sha256"] if manifest else None,
        "target_array_sha256": manifest["target_sha256"][a.teacher_views] if manifest else None,
        "four_target_definition": manifest.get("target_definition", "mean of four aligned views") if manifest else None,
        "distill_l1_weight": 1.0 if manifest else 0.0,
        "training_images": training_image_count,
        "batch_source": "lossless precomputed DIV2K stream"
        if a.stream
        else "sampled directly from DIV2K pairs",
        "development_ids": DEV,
        "confirmation_ids": CONFIRM,
        "validation_input_lr": SIDE,
        "validation_scored_lr": 32,
        "validation_positions_in_quarters": positions,
        "history": [],
        "loss": [],
    }
    best_step, best_psnr = 0, -np.inf
    for step in range(a.steps + 1):
        if step:
            if a.stream:
                low = ms.Tensor(low_patches[step - 1].astype(np.float32) / 255)
                high = ms.Tensor(high_patches[step - 1].astype(np.float32) / 255)
            else:
                low, high = random_batch(files, rng, a.patch, a.batch)
            model.set_train(True)
            start = perf_counter()
            target = () if targets is None else (ms.Tensor(np.array(targets[step - 1])),)
            loss, grads = gradient(low, high, *target)
            optimizer(grads)
            if a.device == "Ascend":
                ms.runtime.synchronize()
            value = float(loss.asnumpy())
            if not np.isfinite(value):
                raise ValueError(f"nonfinite training loss at step {step}")
            record["loss"].append([step, value, perf_counter() - start])
        if step % a.every == 0 or step == a.steps:
            rows = evaluate(DEV)
            mean = np.mean(rows, axis=0).tolist()
            record["history"].append({"step": step, "mean": mean, "scores": rows})
            if mean[0] > best_psnr:
                best_step, best_psnr = step, mean[0]
                if step:
                    ms.save_checkpoint(model, str(a.output / f"step-{step}.ckpt"))
            record["selected_step"] = best_step
            save_record(a.output / "result.json", record)
            print("development", step, mean, flush=True)
    if a.keep_final and best_step != a.steps:
        ms.save_checkpoint(model, str(a.output / f"step-{a.steps}.ckpt"))
    source = a.checkpoint if best_step == 0 else a.output / f"step-{best_step}.ckpt"
    model = load_model(model, source)
    record["confirmation"] = evaluate(CONFIRM)
    record["confirmation_mean"] = np.mean(record["confirmation"], axis=0).tolist()
    save_record(a.output / "result.json", record)
    print("confirmation", best_step, record["confirmation_mean"], flush=True)


if __name__ == "__main__":
    main()
