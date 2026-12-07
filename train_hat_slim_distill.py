"""Resumable Layer-Aligned Feature + Output Self-Distillation for HAT-Slim (12G -> keep_indices)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import WINDOW
from evaluate_set14 import metrics
from hat_slim import (
    HATSlim,
    extract_hat_polyphase_kernel,
    install_hat_fused_attention,
    install_hat_polyphase_tail,
    predict_hat_whole,
    prepare_hat_batch_geometry,
    profile_hat_slim,
)
from pilot_drct_head import save_record
from region_pilot import digest
from train_div2k import load_pair
from train_drct_folded_stage2 import (
    BT601_OFFSET,
    BT601_WEIGHTS,
    apply_params,
    configure_device,
    discover_training_pairs,
    locate_validation_pairs,
    lr_at_step,
    mean_metrics,
    optimizer_state,
    peak_memory_bytes,
    reset_peak_memory,
    save_arrays,
    snapshot_params,
    sync_device,
)


class HATSlimDistillLoss(nn.Cell):
    """4px-shaved Charbonnier KD+HR (+ optional Y-MSE polish) + variance-normalized layer-aligned feature MSE."""

    def __init__(
        self,
        w_kd: float = 1.0,
        w_hr: float = 0.50,
        w_y_mse: float = 0.0,
        w_y_mse_kd: float = 0.0,
    ):
        super().__init__()
        self.w_kd = float(w_kd)
        self.w_hr = float(w_hr)
        self.w_y_mse = float(w_y_mse)
        self.w_y_mse_kd = float(w_y_mse_kd)
        self.y_weights = ms.Tensor(BT601_WEIGHTS.reshape(1, 3, 1, 1))
        self.y_offset = ms.Tensor(float(BT601_OFFSET), ms.float32)

    def to_y(self, rgb):
        return self.y_offset + ops.sum(rgb * self.y_weights, dim=1, keepdim=True)

    def construct(self, pred, hr, hat, s_feats, t_feats, w_feat_t):
        p = pred[:, :, 4:-4, 4:-4]
        h = hr[:, :, 4:-4, 4:-4]
        t = hat[:, :, 4:-4, 4:-4]
        py = self.to_y(p)
        hy = self.to_y(h)
        ty = self.to_y(t)

        l_kd = ops.mean(ops.sqrt((py - ty) ** 2 + 1e-6)) + 0.25 * ops.mean(ops.sqrt((p - t) ** 2 + 1e-6))
        l_hr = ops.mean(ops.sqrt((py - hy) ** 2 + 1e-6)) + 0.25 * ops.mean(ops.sqrt((p - h) ** 2 + 1e-6))
        total = self.w_kd * l_kd + self.w_hr * l_hr

        if self.w_y_mse > 0.0:
            total = total + self.w_y_mse * ops.mean((py - hy) ** 2)
        if self.w_y_mse_kd > 0.0:
            total = total + self.w_y_mse_kd * ops.mean((py - ty) ** 2)

        feat_acc = ms.Tensor(0.0, ms.float32)
        n_layers = float(len(s_feats))
        for sk, tk in zip(s_feats, t_feats):
            tk_sg = ops.stop_gradient(tk)
            t_mean = ops.mean(tk_sg, axis=(1, 2), keep_dims=True)
            var_k = ops.stop_gradient(ops.mean((tk_sg - t_mean) ** 2, axis=(1, 2, 3)) + 1e-4)
            l_k = ops.mean(ops.mean((sk - tk_sg) ** 2, axis=(1, 2, 3)) / var_k)
            feat_acc = feat_acc + l_k
        total = total + w_feat_t * (feat_acc / n_layers)
        return total


def feat_weight_at_step(step: int, feat_steps: int, w_feat: float) -> float:
    if w_feat <= 0.0 or feat_steps <= 0 or step >= feat_steps:
        return 0.0
    progress = float(step) / float(feat_steps)
    return float(0.5 * w_feat * (1.0 + math.cos(math.pi * progress)))


def parse_indices(spec: str) -> list[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def build_student_and_teacher(hat_ema: Path, keep_indices: list[int], teacher_indices: list[int]):
    with np.load(hat_ema, allow_pickle=False) as archive:
        student = HATSlim(archive, keep_indices=keep_indices)
        teacher = HATSlim(archive, keep_indices=teacher_indices)
    teacher.set_train(False)
    for p in teacher.get_parameters():
        p.requires_grad = False
    teacher_pos = [teacher_indices.index(g) for g in keep_indices]
    return student, teacher, teacher_pos


def sample_micro_batch_np(train_pairs, patch_size: int, micro_batch: int, seed: int, step: int, micro_idx: int):
    if not train_pairs:
        rng = np.random.default_rng([seed, step, micro_idx])
        x_np = rng.uniform(0.0, 1.0, (micro_batch, 3, patch_size, patch_size)).astype(np.float32)
        y_np = rng.uniform(0.0, 1.0, (micro_batch, 3, 4 * patch_size, 4 * patch_size)).astype(np.float32)
        return x_np, y_np

    inputs, targets = [], []
    for sample_idx in range(micro_batch):
        rng = np.random.default_rng([seed, step, micro_idx, sample_idx])
        lr_path, hr_path, lw, lh = train_pairs[int(rng.integers(len(train_pairs)))]
        low, high = load_pair(lr_path, hr_path)
        y = int(rng.integers(lh - patch_size + 1))
        x = int(rng.integers(lw - patch_size + 1))
        rot = int(rng.integers(4))
        flip = bool(rng.integers(2))
        lr_crop = low[y : y + patch_size, x : x + patch_size]
        hr_crop = high[4 * y : 4 * (y + patch_size), 4 * x : 4 * (x + patch_size)]
        lr_aug = np.rot90(lr_crop, rot)
        hr_aug = np.rot90(hr_crop, rot)
        if flip:
            lr_aug = lr_aug[:, ::-1]
            hr_aug = hr_aug[:, ::-1]
        inputs.append(lr_aug)
        targets.append(hr_aug)
    x_np = np.ascontiguousarray(np.stack(inputs).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)
    y_np = np.ascontiguousarray(np.stack(targets).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)
    return x_np, y_np


def evaluate_hat_split(model: HATSlim, split_pairs: dict[str, tuple[Path, Path]]) -> dict[str, list[float]]:
    model.set_train(False)
    scores = {}
    for img_id, (lr_path, hr_path) in split_pairs.items():
        low, high = load_pair(lr_path, hr_path)
        sr_float = predict_hat_whole(model, low, fused=False)
        sr_u8 = np.rint(np.clip(sr_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        psnr, ssim = metrics(Image.fromarray(high), Image.fromarray(sr_u8))
        if not np.isfinite((psnr, ssim)).all():
            raise ValueError(f"Nonfinite score on {img_id}")
        scores[img_id] = [float(psnr), float(ssim)]
    return scores


def check_hat_refold_parity(
    hat_ema: Path, keep_indices: list[int], student: HATSlim, example_rgb: np.ndarray, device: str
):
    h, w = example_rgb.shape[:2]
    padded = np.pad(example_rgb, ((0, (-h) % WINDOW), (0, (-w) % WINDOW), (0, 0)), mode="reflect")
    x = ms.Tensor(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0))
    mask, overlap = prepare_hat_batch_geometry(*padded.shape[:2], batch=1, fused=False)
    student.set_train(False)
    linear_out = student(x, mask, overlap).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    weight, bias = extract_hat_polyphase_kernel(student)

    with np.load(hat_ema, allow_pickle=False) as archive:
        refolded = HATSlim(archive, keep_indices=keep_indices)
    apply_params(refolded, snapshot_params(student))
    install_hat_polyphase_tail(refolded, (weight, bias))
    refolded.set_train(False)
    poly_out = refolded(x, mask, overlap).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)

    max_float_abs = float(np.max(np.abs(linear_out - poly_out)))
    lin_u8 = np.rint(np.clip(linear_out, 0.0, 1.0) * 255.0).astype(np.int16)
    poly_u8 = np.rint(np.clip(poly_out, 0.0, 1.0) * 255.0).astype(np.int16)
    max_uint8_diff = int(np.max(np.abs(lin_u8 - poly_u8)))
    float_tol = 1e-3 if len(keep_indices) <= 3 else (5e-4 if device == "Ascend" else 1e-5)
    if not np.isfinite(max_float_abs) or max_float_abs > float_tol or max_uint8_diff > 1:
        raise ValueError(f"HAT polyphase refold parity failed: float={max_float_abs}, uint8={max_uint8_diff}")
    result = {
        "max_float_abs": max_float_abs,
        "max_uint8_diff": max_uint8_diff,
        "device": device,
        "deploy_parameters": sum(p.size for p in refolded.get_parameters()),
    }
    if device == "Ascend":
        install_hat_fused_attention(refolded)
        fused_out = predict_hat_whole(refolded, example_rgb, fused=True)
        fused_u8 = np.rint(np.clip(fused_out, 0.0, 1.0) * 255.0).astype(np.int16)
        fused_diff = int(np.max(np.abs(lin_u8 - fused_u8)))
        if fused_diff > 2:
            raise ValueError(f"FusedHABAttention uint8 diff too large: {fused_diff}")
        result["fused_max_uint8_diff"] = fused_diff
    return result, (weight, bias)


def make_grad_fn(student, loss_fn, mask, overlap, opt_params):
    def objective(x, hr, hat, w_feat_t, *t_feats):
        pred, s_feats = student(x, mask, overlap, True)
        return loss_fn(pred, hr, hat, s_feats, t_feats, w_feat_t)

    return ms.value_and_grad(objective, None, opt_params)


def teacher_targets(teacher, t_mask, overlap, teacher_pos: list[int], x_t: ms.Tensor):
    hat_sr, t_all = teacher(x_t, t_mask, overlap, True)
    hat_t = ops.stop_gradient(hat_sr)
    t_feats = tuple(ops.stop_gradient(t_all[pos]) for pos in teacher_pos)
    return hat_t, t_feats


def run_step(
    student, teacher, teacher_pos, grad_fn, opt, params, ema_state, train_pairs, mask, overlap, args, step: int
):
    student.set_train(True)
    current_lr = lr_at_step(step, args.steps, args.warmup, args.lr, args.min_lr)
    ops.assign(opt.learning_rate, ms.Tensor(current_lr, ms.float32))
    w_feat_step = feat_weight_at_step(step, args.feat_steps, args.w_feat)
    w_feat_t = ms.Tensor(w_feat_step, ms.float32)

    accum = None
    total_loss = 0.0
    inv_accum = 1.0 / float(args.accum_steps)
    for micro_idx in range(args.accum_steps):
        x_np, hr_np = sample_micro_batch_np(train_pairs, args.patch, args.micro_batch, args.seed, step, micro_idx)
        x_t = ms.Tensor(x_np)
        hr_t = ms.Tensor(hr_np)
        hat_t, t_feats = teacher_targets(teacher, mask, overlap, teacher_pos, x_t)
        val, grads = grad_fn(x_t, hr_t, hat_t, w_feat_t, *t_feats)
        loss_val = float(val.asnumpy()) * inv_accum
        if not np.isfinite(loss_val):
            raise ValueError(f"Nonfinite loss at step {step}, micro {micro_idx}: {loss_val}")
        total_loss += loss_val
        scaled = tuple(g * inv_accum for g in grads)
        if accum is None:
            accum = list(scaled)
        else:
            for idx in range(len(accum)):
                accum[idx] = accum[idx] + scaled[idx]

    clipped = ops.clip_by_global_norm(tuple(accum), clip_norm=float(args.grad_clip))
    opt(clipped)

    decay = min(float(args.ema_decay), float(step + 1) / float(step + 10))
    one_minus = np.float32(1.0 - decay)
    decay_f32 = np.float32(decay)
    for p in params:
        arr = p.asnumpy()
        ema_state[p.name] = decay_f32 * ema_state[p.name] + one_minus * arr
    return total_loss, current_lr, w_feat_step


def run_smoke(args, keep_indices, teacher_indices, train_pairs, val_pairs, manifest):
    work = args.output / "smoke"
    work.mkdir(parents=True, exist_ok=True)
    student, teacher, teacher_pos = build_student_and_teacher(args.hat_ema, keep_indices, teacher_indices)
    init_state = snapshot_params(student)

    if val_pairs is not None and val_pairs.get("val12") and manifest["val12_ids"][0] in val_pairs["val12"]:
        first_lr, _ = load_pair(*val_pairs["val12"][manifest["val12_ids"][0]])
        crop_lr = first_lr[:32, :32]
    elif train_pairs:
        first_lr, _ = load_pair(train_pairs[0][0], train_pairs[0][1])
        crop_lr = first_lr[:32, :32]
    else:
        crop_lr = np.random.default_rng(7).integers(0, 256, (32, 32, 3), dtype=np.uint8)

    zero_parity, _ = check_hat_refold_parity(args.hat_ema, keep_indices, student, crop_lr, args.device)

    params = student.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    loss_fn = HATSlimDistillLoss(args.w_kd, args.w_hr, args.w_y_mse, args.w_y_mse_kd)
    mask, overlap = prepare_hat_batch_geometry(args.patch, args.patch, batch=args.micro_batch, fused=False)
    grad_fn = make_grad_fn(student, loss_fn, mask, overlap, opt.parameters)

    ema_state = {k: v.copy() for k, v in init_state.items()}
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.steps = 2
    smoke_args.warmup = 1

    reset_peak_memory(args.device)
    x0_np, hr0_np = sample_micro_batch_np(train_pairs, args.patch, args.micro_batch, args.seed, 0, 0)
    x0_t = ms.Tensor(x0_np)
    hat0_t, t_feats0 = teacher_targets(teacher, mask, overlap, teacher_pos, x0_t)
    w_feat0 = ms.Tensor(feat_weight_at_step(0, args.feat_steps, args.w_feat), ms.float32)
    _, g0 = grad_fn(x0_t, ms.Tensor(hr0_np), hat0_t, w_feat0, *t_feats0)
    grad_norms = {}
    for p, g in zip(params, g0):
        arr = g.asnumpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite gradient on {p.name}")
        grad_norms[p.name] = float(np.linalg.norm(arr))

    last_group = f"groups.{len(keep_indices) - 1}."
    required_groups = {
        "conv_first": any("conv_first" in k and v > 0 for k, v in grad_norms.items()),
        "groups_0": any("groups.0." in k and v > 0 for k, v in grad_norms.items()),
        "groups_last": any(last_group in k and v > 0 for k, v in grad_norms.items()),
        "tail": any("tail." in k and v > 0 for k, v in grad_norms.items()),
    }
    if not all(required_groups.values()):
        raise ValueError(f"Missing nonzero gradients at step 0: {required_groups}")

    loss0, lr0, wf0 = run_step(
        student, teacher, teacher_pos, grad_fn, opt, params, ema_state, train_pairs, mask, overlap, smoke_args, 0
    )
    resume_path = work / "smoke-resume.npz"
    state_arrays = {f"p__{k}": v for k, v in snapshot_params(student).items()}
    state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
    for idx, s in enumerate(optimizer_state(opt)):
        state_arrays[f"o__{idx}"] = s.asnumpy()
    save_arrays(resume_path, step=np.array([1], dtype=np.int64), **state_arrays)

    loss1_direct, lr1, wf1 = run_step(
        student, teacher, teacher_pos, grad_fn, opt, params, ema_state, train_pairs, mask, overlap, smoke_args, 1
    )
    direct_params = snapshot_params(student)
    direct_ema = {k: v.copy() for k, v in ema_state.items()}

    student_r, _, _ = build_student_and_teacher(args.hat_ema, keep_indices, teacher_indices)
    params_r = student_r.trainable_params()
    for p in params_r:
        p.requires_grad = True
    opt_r = nn.Adam(params_r, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    grad_fn_r = make_grad_fn(student_r, loss_fn, mask, overlap, opt_r.parameters)
    with np.load(resume_path, allow_pickle=False) as z:
        apply_params(student_r, {p.name: z[f"p__{p.name}"] for p in params_r})
        ema_r = {p.name: z[f"e__{p.name}"].copy() for p in params_r}
        for idx, s in enumerate(optimizer_state(opt_r)):
            s.set_data(ms.Tensor(z[f"o__{idx}"]))
    loss1_resumed, _, _ = run_step(
        student_r, teacher, teacher_pos, grad_fn_r, opt_r, params_r, ema_r, train_pairs, mask, overlap, smoke_args, 1
    )
    resumed_params = snapshot_params(student_r)
    resume_max_param_diff = max(float(np.max(np.abs(direct_params[k] - resumed_params[k]))) for k in direct_params)
    resume_max_ema_diff = max(float(np.max(np.abs(direct_ema[k] - ema_r[k]))) for k in direct_ema)
    resume_tol = 1e-5 if args.device == "Ascend" else 5e-6
    if abs(loss1_direct - loss1_resumed) > resume_tol or resume_max_param_diff > resume_tol or resume_max_ema_diff > resume_tol:
        raise ValueError(f"Resume parity failed: {abs(loss1_direct - loss1_resumed)}, {resume_max_param_diff}")

    apply_params(student, direct_ema)
    trained_parity, _ = check_hat_refold_parity(args.hat_ema, keep_indices, student, crop_lr, args.device)
    sync_device(args.device)
    peak_bytes = peak_memory_bytes(args.device)

    summary = {
        "device": args.device,
        "mindspore": ms.__version__,
        "keep_indices": keep_indices,
        "teacher_indices": teacher_indices,
        "trainable_parameters": sum(p.size for p in params),
        "gradient_routing": required_groups,
        "zero_step_refold_parity": zero_parity,
        "trained_ema_refold_parity": trained_parity,
        "steps": {
            "step0_loss": loss0,
            "step0_lr": lr0,
            "step0_w_feat": wf0,
            "step1_loss_direct": loss1_direct,
            "step1_loss_resumed": loss1_resumed,
            "step1_lr": lr1,
            "step1_w_feat": wf1,
        },
        "resume_parity": {
            "loss_abs_diff": abs(loss1_direct - loss1_resumed),
            "max_param_abs_diff": resume_max_param_diff,
            "max_ema_abs_diff": resume_max_ema_diff,
        },
        "peak_allocated_bytes": peak_bytes,
    }
    save_record(work / "smoke.json", summary)
    print("HAT_SLIM_SMOKE_COMPLETE", digest(work / "smoke.json"), flush=True)
    return summary


def run_train(args, keep_indices, teacher_indices, provenance, train_pairs, val_pairs):
    work = args.output / "train"
    work.mkdir(parents=True, exist_ok=True)
    resume_path = work / "resume.npz"
    training_json = work / "training.json"
    final_ema_path = work / "final-ema.npz"
    final_raw_path = work / "final-raw.npz"
    best_ema_path = work / "best-ema.npz"

    if training_json.is_file() and final_ema_path.is_file() and final_raw_path.is_file():
        saved = json.loads(training_json.read_text())
        if saved.get("provenance") != provenance:
            raise ValueError("Existing training.json belongs to another provenance")
        if saved.get("completed_steps") == args.steps and digest(final_ema_path) == saved.get("final_ema_sha256"):
            print("HAT_SLIM_TRAIN_ALREADY_COMPLETE", digest(training_json), flush=True)
            return saved

    student, teacher, teacher_pos = build_student_and_teacher(args.hat_ema, keep_indices, teacher_indices)
    init_state = snapshot_params(student)
    params = student.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    loss_fn = HATSlimDistillLoss(args.w_kd, args.w_hr, args.w_y_mse, args.w_y_mse_kd)
    mask, overlap = prepare_hat_batch_geometry(args.patch, args.patch, batch=args.micro_batch, fused=False)
    grad_fn = make_grad_fn(student, loss_fn, mask, overlap, opt.parameters)

    ema_state = {k: v.copy() for k, v in init_state.items()}
    start_step = 0
    log = {
        "provenance": provenance,
        "trainable_parameters": sum(p.size for p in params),
        "losses": [],
        "lrs": [],
        "val12_zero": None,
        "val12_history": [],
        "best_val12_step": None,
        "best_val12_mean": None,
        "confirm8_eval": {},
        "train_seconds": 0.0,
        "peak_allocated_bytes": 0,
    }

    if resume_path.is_file():
        with np.load(resume_path, allow_pickle=False) as z:
            saved_log = json.loads(str(z["log"]))
            if saved_log.get("provenance") != provenance:
                raise ValueError("Existing resume.npz belongs to another provenance")
            start_step = int(z["step"][0])
            log = saved_log
            apply_params(student, {p.name: z[f"p__{p.name}"] for p in params})
            ema_state = {p.name: z[f"e__{p.name}"].copy() for p in params}
            for idx, s in enumerate(optimizer_state(opt)):
                s.set_data(ms.Tensor(z[f"o__{idx}"]))
        print("HAT_SLIM_RESUMED", start_step, flush=True)
    else:
        zero_scores = evaluate_hat_split(student, val_pairs["val12"])
        zero_mean = mean_metrics(zero_scores)
        log["val12_zero"] = {"rows": zero_scores, "mean": zero_mean}
        log["best_val12_step"] = 0
        log["best_val12_mean"] = zero_mean
        save_arrays(best_ema_path, **init_state)
        print("HAT_SLIM_VAL12_ZERO", zero_mean, flush=True)

    reset_peak_memory(args.device)
    tick = perf_counter()
    for step in range(start_step, args.steps):
        loss_val, current_lr, w_feat_step = run_step(
            student, teacher, teacher_pos, grad_fn, opt, params, ema_state, train_pairs, mask, overlap, args, step
        )
        log["losses"].append(loss_val)
        log["lrs"].append(current_lr)

        completed = step + 1
        should_eval = (args.eval_every > 0 and completed % args.eval_every == 0) or completed == args.steps
        if should_eval:
            raw_backup = snapshot_params(student)
            apply_params(student, ema_state)
            eval_rows = evaluate_hat_split(student, val_pairs["val12"])
            eval_mean = mean_metrics(eval_rows)
            apply_params(student, raw_backup)
            zero_mean = log["val12_zero"]["mean"]
            delta = [eval_mean[0] - zero_mean[0], eval_mean[1] - zero_mean[1]]
            log["val12_history"].append({"step": completed, "mean": eval_mean, "delta_vs_zero": delta, "rows": eval_rows})
            if eval_mean[0] > log["best_val12_mean"][0]:
                log["best_val12_step"] = completed
                log["best_val12_mean"] = eval_mean
                save_arrays(best_ema_path, **ema_state)
            print("HAT_SLIM_VAL12", completed, eval_mean, "delta_vs_pruned=", delta, flush=True)

        if completed % args.save_every == 0 or completed == args.steps:
            sync_device(args.device)
            log["train_seconds"] += perf_counter() - tick
            log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], peak_memory_bytes(args.device))
            state_arrays = {f"p__{k}": v for k, v in snapshot_params(student).items()}
            state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
            for idx, s in enumerate(optimizer_state(opt)):
                state_arrays[f"o__{idx}"] = s.asnumpy()
            save_arrays(resume_path, step=np.array([completed], dtype=np.int64), log=json.dumps(log), **state_arrays)
            print(
                "HAT_SLIM_TRAIN",
                completed,
                f"{loss_val:.6f}",
                f"{current_lr:.3e}",
                f"w_feat={w_feat_step:.4f}",
                f"{log['train_seconds']:.1f}s",
                flush=True,
            )
            tick = perf_counter()

    save_arrays(final_ema_path, **ema_state)
    save_arrays(final_raw_path, **snapshot_params(student))

    # Evaluate untouched confirm8 on best-ema and final-ema
    apply_params(student, ema_state)
    final_c8 = evaluate_hat_split(student, val_pairs["confirm8"])
    log["confirm8_eval"]["final_ema"] = {"rows": final_c8, "mean": mean_metrics(final_c8)}
    print("HAT_SLIM_CONFIRM8_FINAL", log["confirm8_eval"]["final_ema"]["mean"], flush=True)
    if best_ema_path.is_file() and log["best_val12_step"] != args.steps:
        with np.load(best_ema_path, allow_pickle=False) as z:
            apply_params(student, {k: z[k].copy() for k in init_state})
        best_c8 = evaluate_hat_split(student, val_pairs["confirm8"])
        log["confirm8_eval"]["best_ema"] = {"rows": best_c8, "mean": mean_metrics(best_c8)}
        print("HAT_SLIM_CONFIRM8_BEST", log["best_val12_step"], log["confirm8_eval"]["best_ema"]["mean"], flush=True)

    log.update({
        "completed_steps": args.steps,
        "final_ema_sha256": digest(final_ema_path),
        "final_raw_sha256": digest(final_raw_path),
        "best_ema_sha256": digest(best_ema_path),
    })
    save_record(training_json, log)
    print("HAT_SLIM_TRAIN_COMPLETE", digest(training_json), flush=True)
    return log


def run_export(args, keep_indices, manifest, provenance, val_pairs):
    train_dir = args.output / "train"
    train_log = json.loads((train_dir / "training.json").read_text())
    if args.candidate == "best" and (train_dir / "best-ema.npz").is_file() and train_log.get("best_val12_step", 0) > 0:
        cand_path = train_dir / "best-ema.npz"
        cand_label = f"best-ema-step{train_log['best_val12_step']}"
    else:
        cand_path = train_dir / "final-ema.npz"
        cand_label = f"final-ema-step{train_log['completed_steps']}"

    with np.load(args.hat_ema, allow_pickle=False) as archive:
        student = HATSlim(archive, keep_indices=keep_indices)
    with np.load(cand_path, allow_pickle=False) as z:
        apply_params(student, {p.name: z[p.name].copy() for p in student.trainable_params()})

    export_dir = args.output / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = export_dir / "stage2-hat-slim.ckpt"
    kernel_path = export_dir / "stage2-hat-slim-upsample-interior.npz"
    ms.save_checkpoint(student, str(ckpt_path))
    base_prof = profile_hat_slim(student, side=64)

    first_lr, _ = load_pair(*val_pairs["val12"][manifest["val12_ids"][0]])
    parity, (weight, bias) = check_hat_refold_parity(args.hat_ema, keep_indices, student, first_lr[:64, :64], args.device)
    save_arrays(kernel_path, weight=weight, bias=bias)
    install_hat_polyphase_tail(student, (weight, bias))
    poly_prof = profile_hat_slim(student, side=64)

    summary = {
        "provenance": provenance,
        "keep_indices": keep_indices,
        "candidate_label": cand_label,
        "candidate_sha256": digest(cand_path),
        "ckpt_sha256": digest(ckpt_path),
        "kernel_sha256": digest(kernel_path),
        "base_profile_64": base_prof,
        "polyphase_profile_64": poly_prof,
        "refold_parity": parity,
        "completed_steps": train_log["completed_steps"],
    }
    summary_path = export_dir / "export.json"
    save_record(summary_path, summary)
    print("HAT_SLIM_EXPORT_COMPLETE", digest(summary_path), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hat_ema", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-dir", action="append", type=Path, default=[])
    parser.add_argument("--val-dir", action="append", type=Path, default=[])
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--mode", choices=("smoke", "train", "export", "all"), default="all")
    parser.add_argument("--keep-indices", default="0,2,4,6,8,10,11")
    parser.add_argument("--teacher-indices", default="")
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--feat-steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--w-kd", type=float, default=1.0)
    parser.add_argument("--w-hr", type=float, default=0.50)
    parser.add_argument("--w-feat", type=float, default=0.20)
    parser.add_argument("--w-y-mse", type=float, default=0.0)
    parser.add_argument("--w-y-mse-kd", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--candidate", choices=("best", "final"), default="best")
    args = parser.parse_args()

    if args.patch % WINDOW != 0:
        parser.error(f"--patch must be a multiple of window size {WINDOW}")

    keep_indices = parse_indices(args.keep_indices)
    teacher_indices = parse_indices(args.teacher_indices) if args.teacher_indices.strip() else list(range(12))
    if not set(keep_indices).issubset(set(teacher_indices)):
        parser.error(f"keep_indices {keep_indices} must be a subset of teacher_indices {teacher_indices}")

    manifest = json.loads(args.manifest.read_text())
    excluded = set(manifest["val12_ids"]) | set(manifest["confirm8_ids"])
    train_pairs = []
    if args.train_dir:
        train_pairs, _ = discover_training_pairs(args.train_dir, excluded, args.patch)
    elif args.mode != "smoke":
        parser.error("--train-dir is required unless --mode smoke")

    val_pairs = None
    if args.val_dir or args.mode != "smoke":
        val_roots = list(dict.fromkeys([*args.val_dir, *args.train_dir]))
        val_pairs, missing = locate_validation_pairs(manifest, val_roots)
        if args.mode != "smoke" and (missing["val12"] or missing["confirm8"]):
            parser.error(f"Missing validation pairs: {missing}")

    configure_device(args.device)
    repo = Path(__file__).resolve().parent
    sources = {
        name: digest(repo / name)
        for name in (
            Path(__file__).name,
            "hat_slim.py",
            "hat_l_mindspore.py",
            "drct_l.py",
            "drct_polyphase_tail.py",
            "evaluate_set14.py",
            "probe_drct_fold_upsampler.py",
            "probe_drct_fused_attention.py",
            "train_drct_folded_stage2.py",
        )
    }
    train_list_sha = hashlib.sha256(
        json.dumps([[p[0].name, p[1].name, p[2], p[3]] for p in train_pairs]).encode("utf-8")
    ).hexdigest()
    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
        "hat_ema_sha256": digest(args.hat_ema),
        "manifest_sha256": digest(args.manifest),
        "sources": sources,
        "keep_indices": keep_indices,
        "teacher_indices": teacher_indices,
        "train_pairs_count": len(train_pairs),
        "train_list_sha256": train_list_sha,
        "patch": args.patch,
        "micro_batch": args.micro_batch,
        "accum_steps": args.accum_steps,
        "steps": args.steps,
        "feat_steps": args.feat_steps,
        "warmup": args.warmup,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "ema_decay": args.ema_decay,
        "grad_clip": args.grad_clip,
        "loss_weights": {
            "w_kd": args.w_kd,
            "w_hr": args.w_hr,
            "w_feat": args.w_feat,
            "w_y_mse": args.w_y_mse,
            "w_y_mse_kd": args.w_y_mse_kd,
        },
        "seed": args.seed,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_smoke(args, keep_indices, teacher_indices, train_pairs, val_pairs, manifest)
        return
    if args.mode in ("train", "all"):
        run_train(args, keep_indices, teacher_indices, provenance, train_pairs, val_pairs)
    if args.mode in ("export", "all"):
        run_export(args, keep_indices, manifest, provenance, val_pairs)


if __name__ == "__main__":
    main()
