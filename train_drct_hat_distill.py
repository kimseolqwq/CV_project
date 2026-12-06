"""Resumable full-network HAT-L -> Folded DRCT-L knowledge distillation, WiSE-FT, and polyphase export."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import WINDOW, reflect_pad_rgb, shifted_mask
from pilot_drct_head import save_record
from region_pilot import digest
from train_div2k import load_pair
from train_drct_cwcab_stage2 import build_student, check_refold_parity_any, evaluate_split_model
from train_drct_folded_stage2 import (
    Stage2Loss,
    WISEFT_ALPHAS,
    apply_params,
    bootstrap_summary,
    configure_device,
    locate_validation_pairs,
    lr_at_step,
    mean_metrics,
    optimizer_state,
    peak_memory_bytes,
    reset_peak_memory,
    save_arrays,
    snapshot_params,
    sync_device,
    verify_prior_assets,
)


class HATDistillLoss(nn.Cell):
    """Balanced HAT-L KD + HR supervision with Y/RGB MSE, Y Charbonnier, and differentiable Y-SSIM."""

    def __init__(
        self,
        w_kd: float = 1.0,
        w_hr: float = 0.20,
        w_y_mse: float = 1.0,
        w_rgb_mse: float = 0.25,
        w_charb: float = 0.01,
        w_ssim_kd: float = 0.003,
        w_ssim_hr: float = 0.002,
    ):
        super().__init__()
        self.w_kd = float(w_kd)
        self.w_hr = float(w_hr)
        self.w_charb = float(w_charb)
        self.kd_loss = Stage2Loss(w_y_mse=w_y_mse, w_rgb_mse=w_rgb_mse, w_ssim=w_ssim_kd, w_l1=0.0)
        self.hr_loss = Stage2Loss(w_y_mse=w_y_mse, w_rgb_mse=w_rgb_mse, w_ssim=w_ssim_hr, w_l1=0.0)

    def construct(self, pred, hr, hat):
        total = self.kd_loss(pred, hat) * self.w_kd
        if self.w_charb > 0.0:
            py = self.kd_loss.to_y(pred[:, :, 4:-4, 4:-4])
            ty = self.kd_loss.to_y(hat[:, :, 4:-4, 4:-4])
            charb = ops.mean(ops.sqrt((py - ty) ** 2 + 1e-6))
            total = total + charb * (self.w_kd * self.w_charb)
        if self.w_hr > 0.0:
            total = total + self.hr_loss(pred, hr) * self.w_hr
        return total


class HATPsnrDistillLoss(nn.Cell):
    """Scale-normalized PSNR-domain HAT-L KD + non-negative log-MSE HR anchor."""

    def __init__(
        self,
        w_kd: float = 1.0,
        w_hr: float = 0.25,
        w_rgb_ratio: float = 0.25,
        w_ssim_kd: float = 0.0,
        w_ssim_hr: float = 0.0,
    ):
        super().__init__()
        self.w_kd = float(w_kd)
        self.w_hr = float(w_hr)
        self.w_rgb_ratio = float(w_rgb_ratio)
        self.w_ssim_kd = float(w_ssim_kd)
        self.w_ssim_hr = float(w_ssim_hr)
        self.kd_loss = Stage2Loss(w_y_mse=1.0, w_rgb_mse=w_rgb_ratio, w_ssim=w_ssim_kd, w_l1=0.0)
        self.hr_loss = Stage2Loss(w_y_mse=1.0, w_rgb_mse=w_rgb_ratio, w_ssim=w_ssim_hr, w_l1=0.0)

    def construct(self, pred, hr, hat):
        p = pred[:, :, 4:-4, 4:-4]
        h = hr[:, :, 4:-4, 4:-4]
        t = hat[:, :, 4:-4, 4:-4]
        py = self.kd_loss.to_y(p)
        hy = self.kd_loss.to_y(h)
        ty = self.kd_loss.to_y(t)

        mse_y_kd = ops.mean((py - ty) ** 2, axis=(1, 2, 3))
        mse_rgb_kd = ops.mean((p - t) ** 2, axis=(1, 2, 3))
        scale_y = ops.stop_gradient(ops.mean((ty - hy) ** 2, axis=(1, 2, 3)) + 1e-5)
        scale_rgb = ops.stop_gradient(ops.mean((t - h) ** 2, axis=(1, 2, 3)) + 1e-5)
        l_kd = 0.5 * ops.mean(mse_y_kd / scale_y) + 0.5 * self.w_rgb_ratio * ops.mean(mse_rgb_kd / scale_rgb)

        mse_y_hr = ops.mean((py - hy) ** 2, axis=(1, 2, 3))
        mse_rgb_hr = ops.mean((p - h) ** 2, axis=(1, 2, 3))
        l_hr = 0.5 * ops.mean(ops.log(mse_y_hr * 1e6 + 1.0)) + 0.5 * self.w_rgb_ratio * ops.mean(ops.log(mse_rgb_hr * 1e6 + 1.0))

        total = self.w_kd * l_kd + self.w_hr * l_hr
        if self.w_ssim_kd > 0.0:
            total = total + self.w_ssim_kd * (1.0 - self.kd_loss.ssim_y(py, ty))
        if self.w_ssim_hr > 0.0:
            total = total + self.w_ssim_hr * (1.0 - self.hr_loss.ssim_y(py, hy))
        return total


def build_loss_fn(args) -> nn.Cell:
    if args.loss_mode == "psnr_norm":
        return HATPsnrDistillLoss(
            w_kd=args.w_kd,
            w_hr=args.w_hr,
            w_rgb_ratio=args.w_rgb_mse,
            w_ssim_kd=args.w_ssim_kd,
            w_ssim_hr=args.w_ssim_hr,
        )
    return HATDistillLoss(
        args.w_kd, args.w_hr, args.w_y_mse, args.w_rgb_mse, args.w_charb, args.w_ssim_kd, args.w_ssim_hr
    )


def discover_cache_files(cache_dir: Path) -> list[Path]:
    files = sorted(cache_dir.glob("crop_*.npz"))
    if not files:
        raise FileNotFoundError(f"No cached crop_*.npz files found in {cache_dir}")
    return files


def sample_cached_micro_batch(
    crop_files: list[Path],
    patch_size: int,
    margin: int,
    micro_batch: int,
    seed: int,
    step: int,
    micro_idx: int,
):
    xs, hrs, hats = [], [], []
    n_files = len(crop_files)
    for sample_idx in range(micro_batch):
        rng = np.random.default_rng([seed, step, micro_idx, sample_idx])
        path = crop_files[int(rng.integers(n_files))]
        with np.load(path, allow_pickle=False) as z:
            lr = z["lr"]
            hr = z["hr"]
            hat = np.clip(z["hat"].astype(np.float32), 0.0, 1.0)
        lh, lw = lr.shape[:2]
        if min(lh, lw) < patch_size:
            raise ValueError(f"Cached crop {path} ({lw}x{lh}) smaller than patch={patch_size}")
        eff_margin_y = min(margin, (lh - patch_size) // 2)
        eff_margin_x = min(margin, (lw - patch_size) // 2)
        y_hi = lh - patch_size - eff_margin_y
        x_hi = lw - patch_size - eff_margin_x
        y = eff_margin_y if y_hi <= eff_margin_y else int(rng.integers(eff_margin_y, y_hi + 1))
        x = eff_margin_x if x_hi <= eff_margin_x else int(rng.integers(eff_margin_x, x_hi + 1))
        rot = int(rng.integers(4))
        flip = bool(rng.integers(2))

        lr_c = lr[y : y + patch_size, x : x + patch_size]
        hr_c = hr[4 * y : 4 * (y + patch_size), 4 * x : 4 * (x + patch_size)]
        hat_c = hat[4 * y : 4 * (y + patch_size), 4 * x : 4 * (x + patch_size)]

        lr_aug = np.rot90(lr_c, rot)
        hr_aug = np.rot90(hr_c, rot)
        hat_aug = np.rot90(hat_c, rot)
        if flip:
            lr_aug = lr_aug[:, ::-1]
            hr_aug = hr_aug[:, ::-1]
            hat_aug = hat_aug[:, ::-1]

        xs.append(lr_aug)
        hrs.append(hr_aug)
        hats.append(hat_aug)

    x_np = np.ascontiguousarray(np.stack(xs).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)
    hr_np = np.ascontiguousarray(np.stack(hrs).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0)
    hat_np = np.ascontiguousarray(np.stack(hats).transpose(0, 3, 1, 2), dtype=np.float32)
    return x_np, hr_np, hat_np


def make_grad_fn(model, loss_fn, mask, opt_params):
    def objective(x, hr, hat):
        pred = model(x, mask)
        return loss_fn(pred, hr, hat)

    return ms.value_and_grad(objective, None, opt_params)


def run_step(model, grad_fn, opt, params, ema_state, crop_files, args, step: int):
    model.set_train(True)
    current_lr = lr_at_step(step, args.steps, args.warmup, args.lr, args.min_lr)
    ops.assign(opt.learning_rate, ms.Tensor(current_lr, ms.float32))

    accum = None
    total_loss = 0.0
    inv_accum = 1.0 / float(args.accum_steps)
    for micro_idx in range(args.accum_steps):
        x_np, hr_np, hat_np = sample_cached_micro_batch(
            crop_files, args.patch, args.margin, args.micro_batch, args.seed, step, micro_idx
        )
        val, grads = grad_fn(ms.Tensor(x_np), ms.Tensor(hr_np), ms.Tensor(hat_np))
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
    return total_loss, current_lr


def _smoke_example_lr(manifest, val_pairs, crop_files: list[Path]) -> np.ndarray:
    if val_pairs is not None and val_pairs.get("val12"):
        first_val_id = manifest["val12_ids"][0]
        if first_val_id in val_pairs["val12"]:
            first_lr, _ = load_pair(*val_pairs["val12"][first_val_id])
            return first_lr[:32, :32]
    with np.load(crop_files[0], allow_pickle=False) as z:
        return z["lr"][:32, :32].copy()


def run_smoke(args, manifest, crop_files, val_pairs):
    work = args.output / "smoke"
    work.mkdir(parents=True, exist_ok=True)
    loss_fn = build_loss_fn(args)

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    init_state = snapshot_params(model)
    crop_lr = _smoke_example_lr(manifest, val_pairs, crop_files)

    zero_identity_max_abs = 0.0
    if args.arch == "cwcab":
        base = build_student("folded", args.prior, args.groups, args.init_folded_ckpt)
        if args.groups != 12:
            for p_base, p_bb in zip(base.trainable_params(), model.backbone.trainable_params()):
                p_base.set_data(ms.Tensor(p_bb.asnumpy()))
        base.set_train(False)
        model.set_train(False)
        padded = reflect_pad_rgb(crop_lr)
        x_check = ms.Tensor(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0))
        m_check = ms.Tensor(shifted_mask(*padded.shape[:2]))
        zero_identity_max_abs = float(np.max(np.abs(base(x_check, m_check).asnumpy() - model(x_check, m_check).asnumpy())))
        if zero_identity_max_abs != 0.0:
            raise ValueError(f"CW-CAB zero-step identity check failed: {zero_identity_max_abs}")

    zero_parity, _ = check_refold_parity_any(args.arch, model, crop_lr, args.device, args.prior, args.groups)

    params = model.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    mask = ms.Tensor(shifted_mask(args.patch, args.patch))
    grad_fn = make_grad_fn(model, loss_fn, mask, opt.parameters)

    ema_state = {k: v.copy() for k, v in init_state.items()}
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.steps = 2
    smoke_args.warmup = 1

    reset_peak_memory(args.device)
    x0, hr0, hat0 = sample_cached_micro_batch(crop_files, args.patch, args.margin, args.micro_batch, args.seed, 0, 0)
    _, g0 = grad_fn(ms.Tensor(x0), ms.Tensor(hr0), ms.Tensor(hat0))
    grad_norms = {}
    for p, g in zip(params, g0):
        arr = g.asnumpy()
        if not np.isfinite(arr).all():
            raise ValueError(f"Nonfinite gradient on {p.name}")
        grad_norms[p.name] = float(np.linalg.norm(arr))
    required_groups = {
        "skip_projection": any("skip_projection" in k and v > 0 for k, v in grad_norms.items()),
        "fc2": any("fc2" in k and v > 0 for k, v in grad_norms.items()),
        "qkv": any("qkv" in k and v > 0 for k, v in grad_norms.items()),
        "upsample": any("upsample" in k and v > 0 for k, v in grad_norms.items()),
    }
    if not all(required_groups.values()):
        raise ValueError(f"Missing nonzero gradients at step 0: {required_groups}")

    loss0, lr0 = run_step(model, grad_fn, opt, params, ema_state, crop_files, smoke_args, 0)
    resume_path = work / "smoke-resume.npz"
    state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
    state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
    for idx, s in enumerate(optimizer_state(opt)):
        state_arrays[f"o__{idx}"] = s.asnumpy()
    save_arrays(resume_path, step=np.array([1], dtype=np.int64), **state_arrays)

    loss1_direct, lr1 = run_step(model, grad_fn, opt, params, ema_state, crop_files, smoke_args, 1)
    direct_params = snapshot_params(model)
    direct_ema = {k: v.copy() for k, v in ema_state.items()}

    model_r = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    params_r = model_r.trainable_params()
    for p in params_r:
        p.requires_grad = True
    opt_r = nn.Adam(params_r, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    grad_fn_r = make_grad_fn(model_r, loss_fn, mask, opt_r.parameters)
    with np.load(resume_path, allow_pickle=False) as z:
        apply_params(model_r, {p.name: z[f"p__{p.name}"] for p in params_r})
        ema_r = {p.name: z[f"e__{p.name}"].copy() for p in params_r}
        for idx, s in enumerate(optimizer_state(opt_r)):
            s.set_data(ms.Tensor(z[f"o__{idx}"]))
    loss1_resumed, _ = run_step(model_r, grad_fn_r, opt_r, params_r, ema_r, crop_files, smoke_args, 1)
    resumed_params = snapshot_params(model_r)
    resume_max_param_diff = max(float(np.max(np.abs(direct_params[k] - resumed_params[k]))) for k in direct_params)
    resume_max_ema_diff = max(float(np.max(np.abs(direct_ema[k] - ema_r[k]))) for k in direct_ema)
    resume_tol = 1e-5 if args.device == "Ascend" else 1e-6
    if abs(loss1_direct - loss1_resumed) > resume_tol or resume_max_param_diff > resume_tol or resume_max_ema_diff > resume_tol:
        raise ValueError(f"Resume parity failed: {abs(loss1_direct - loss1_resumed)}, {resume_max_param_diff}")

    apply_params(model, direct_ema)
    trained_parity, _ = check_refold_parity_any(args.arch, model, crop_lr, args.device, args.prior, args.groups)
    sync_device(args.device)
    peak_bytes = peak_memory_bytes(args.device)

    summary = {
        "device": args.device,
        "mindspore": ms.__version__,
        "arch": args.arch,
        "groups": args.groups,
        "trainable_parameters": sum(p.size for p in params),
        "zero_identity_max_abs": zero_identity_max_abs,
        "gradient_routing": required_groups,
        "zero_step_refold_parity": zero_parity,
        "trained_ema_refold_parity": trained_parity,
        "steps": {
            "step0_loss": loss0,
            "step0_lr": lr0,
            "step1_loss_direct": loss1_direct,
            "step1_loss_resumed": loss1_resumed,
            "step1_lr": lr1,
        },
        "resume_parity": {
            "loss_abs_diff": abs(loss1_direct - loss1_resumed),
            "max_param_abs_diff": resume_max_param_diff,
            "max_ema_abs_diff": resume_max_ema_diff,
        },
        "peak_allocated_bytes": peak_bytes,
    }
    save_record(work / "smoke.json", summary)
    print("HAT_KD_SMOKE_COMPLETE", digest(work / "smoke.json"), flush=True)
    return summary


def run_train(args, manifest, provenance, crop_files, val_pairs):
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
            print("HAT_KD_TRAIN_ALREADY_COMPLETE", digest(training_json), flush=True)
            return saved

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    init_state = snapshot_params(model)
    params = model.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    loss_fn = build_loss_fn(args)
    mask = ms.Tensor(shifted_mask(args.patch, args.patch))
    grad_fn = make_grad_fn(model, loss_fn, mask, opt.parameters)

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
            apply_params(model, {p.name: z[f"p__{p.name}"] for p in params})
            ema_state = {p.name: z[f"e__{p.name}"].copy() for p in params}
            for idx, s in enumerate(optimizer_state(opt)):
                s.set_data(ms.Tensor(z[f"o__{idx}"]))
        print("HAT_KD_RESUMED", start_step, flush=True)
    else:
        zero_scores = evaluate_split_model(model, val_pairs["val12"])
        zero_mean = mean_metrics(zero_scores)
        log["val12_zero"] = {"rows": zero_scores, "mean": zero_mean}
        log["best_val12_step"] = 0
        log["best_val12_mean"] = zero_mean
        save_arrays(best_ema_path, **init_state)
        print("HAT_KD_VAL12_ZERO", zero_mean, flush=True)

    reset_peak_memory(args.device)
    tick = perf_counter()
    for step in range(start_step, args.steps):
        loss_val, current_lr = run_step(model, grad_fn, opt, params, ema_state, crop_files, args, step)
        log["losses"].append(loss_val)
        log["lrs"].append(current_lr)

        completed = step + 1
        should_eval = (args.eval_every > 0 and completed % args.eval_every == 0) or completed == args.steps
        if should_eval:
            raw_backup = snapshot_params(model)
            apply_params(model, ema_state)
            eval_rows = evaluate_split_model(model, val_pairs["val12"])
            eval_mean = mean_metrics(eval_rows)
            apply_params(model, raw_backup)
            zero_rows = log["val12_zero"]["rows"]
            zero_mean = log["val12_zero"]["mean"]
            wins = sum(1 for k, v in eval_rows.items() if v[0] > zero_rows[k][0])
            delta = [eval_mean[0] - zero_mean[0], eval_mean[1] - zero_mean[1]]
            log["val12_history"].append({
                "step": completed,
                "mean": eval_mean,
                "delta_vs_zero": delta,
                "wins": wins,
                "rows": eval_rows,
            })
            best_mean = log["best_val12_mean"]
            better_psnr = eval_mean[0] > best_mean[0]
            ssim_ok = eval_mean[1] >= zero_mean[1]
            if (better_psnr and ssim_ok) or (log["best_val12_step"] == 0 and better_psnr and eval_mean[1] >= zero_mean[1] - 1e-4):
                log["best_val12_step"] = completed
                log["best_val12_mean"] = eval_mean
                save_arrays(best_ema_path, **ema_state)
            print("HAT_KD_VAL12", completed, eval_mean, "delta=", delta, f"wins={wins}/{len(zero_rows)}", flush=True)

        if completed % args.save_every == 0 or completed == args.steps:
            sync_device(args.device)
            log["train_seconds"] += perf_counter() - tick
            log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], peak_memory_bytes(args.device))
            state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
            state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
            for idx, s in enumerate(optimizer_state(opt)):
                state_arrays[f"o__{idx}"] = s.asnumpy()
            save_arrays(resume_path, step=np.array([completed], dtype=np.int64), log=json.dumps(log), **state_arrays)
            print("HAT_KD_TRAIN", completed, f"{loss_val:.6f}", f"{current_lr:.3e}", f"{log['train_seconds']:.1f}s", flush=True)
            tick = perf_counter()

    save_arrays(final_ema_path, **ema_state)
    save_arrays(final_raw_path, **snapshot_params(model))
    log.update({
        "completed_steps": args.steps,
        "final_ema_sha256": digest(final_ema_path),
        "final_raw_sha256": digest(final_raw_path),
        "best_ema_sha256": digest(best_ema_path),
    })
    save_record(training_json, log)
    print("HAT_KD_TRAIN_COMPLETE", digest(training_json), flush=True)
    return log


def run_wiseft(args, manifest, provenance, val_pairs):
    train_dir = args.output / "train"
    training_json = train_dir / "training.json"
    train_log = json.loads(training_json.read_text())
    if train_log.get("provenance") != provenance:
        raise ValueError("training.json provenance mismatch")

    if args.candidate == "best" and (train_dir / "best-ema.npz").is_file() and train_log.get("best_val12_step", 0) > 0:
        cand_path = train_dir / "best-ema.npz"
        cand_label = f"best-ema-step{train_log['best_val12_step']}"
    else:
        cand_path = train_dir / "final-ema.npz"
        cand_label = f"final-ema-step{train_log['completed_steps']}"
    raw_path = train_dir / "final-raw.npz"

    wise_dir = args.output / "wiseft"
    wise_dir.mkdir(parents=True, exist_ok=True)
    out_path = wise_dir / "wiseft-result.json"
    context = {
        "provenance": provenance,
        "candidate_label": cand_label,
        "candidate_sha256": digest(cand_path),
        "final_raw_sha256": digest(raw_path),
        "alphas": list(WISEFT_ALPHAS),
    }
    record = json.loads(out_path.read_text()) if out_path.is_file() else {"context": context, "val12": {}, "confirm8": {}}
    if record["context"] != context:
        raise ValueError("Existing wiseft-result.json belongs to another run")

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    w0 = snapshot_params(model)
    with np.load(cand_path, allow_pickle=False) as z:
        w_ema = {k: z[k].copy() for k in w0}
    with np.load(raw_path, allow_pickle=False) as z:
        w_raw = {k: z[k].copy() for k in w0}

    if "0.0" not in record["val12"] and train_log.get("val12_zero"):
        record["val12"]["0.0"] = train_log["val12_zero"]["rows"]
        save_record(out_path, record)

    arms_val12 = [(str(a), {k: (1.0 - a) * w0[k] + a * w_ema[k] for k in w0}) for a in WISEFT_ALPHAS]
    arms_val12.append(("raw", w_raw))
    for key, state in arms_val12:
        if key in record["val12"]:
            continue
        apply_params(model, state)
        record["val12"][key] = evaluate_split_model(model, val_pairs["val12"])
        save_record(out_path, record)
        print("HAT_KD_WISEFT_VAL12", key, mean_metrics(record["val12"][key]), flush=True)

    val12_zero = record["val12"]["0.0"]
    val12_summaries = {
        key: bootstrap_summary(record["val12"][key], val12_zero, manifest["val12_ids"], args.seed, min_wins=8)
        for key, _ in arms_val12
    }
    eligible = [
        (float(a), val12_summaries[str(a)])
        for a in WISEFT_ALPHAS
        if a > 0.0 and val12_summaries[str(a)]["delta_mean"][1] >= 0.0
    ]
    if eligible:
        selected_alpha = max(eligible, key=lambda item: (item[1]["delta_mean"][0], -item[0]))[0]
        ssim_gate = True
    else:
        non_zero = [(float(a), val12_summaries[str(a)]) for a in WISEFT_ALPHAS if a > 0.0]
        selected_alpha = max(non_zero, key=lambda item: (item[1]["delta_mean"][0], -item[0]))[0]
        ssim_gate = False

    for key, alpha_val in (("0.0", 0.0), (str(selected_alpha), selected_alpha)):
        if key in record["confirm8"]:
            continue
        state = {k: (1.0 - alpha_val) * w0[k] + alpha_val * w_ema[k] for k in w0}
        apply_params(model, state)
        record["confirm8"][key] = evaluate_split_model(model, val_pairs["confirm8"])
        save_record(out_path, record)
        print("HAT_KD_WISEFT_CONFIRM8", key, mean_metrics(record["confirm8"][key]), flush=True)

    confirm8_summary = bootstrap_summary(
        record["confirm8"][str(selected_alpha)],
        record["confirm8"]["0.0"],
        manifest["confirm8_ids"],
        args.seed + 1,
        min_wins=5,
    )
    overall_pass = bool(val12_summaries[str(selected_alpha)]["passes_gate"] and confirm8_summary["passes_gate"])
    record["selection"] = {
        "selected_alpha": selected_alpha,
        "ssim_gate_satisfied_on_val12": ssim_gate,
        "val12_summaries": val12_summaries,
        "confirm8_summary": confirm8_summary,
        "overall_pass": overall_pass,
    }
    save_record(out_path, record)
    print("HAT_KD_WISEFT_COMPLETE", digest(out_path), json.dumps(record["selection"], ensure_ascii=False), flush=True)
    return record


def run_export(args, manifest, provenance, val_pairs):
    wise_path = args.output / "wiseft" / "wiseft-result.json"
    train_dir = args.output / "train"
    train_log = json.loads((train_dir / "training.json").read_text())
    if wise_path.is_file():
        wise = json.loads(wise_path.read_text())
        alpha = args.alpha if args.alpha is not None else float(wise["selection"]["selected_alpha"])
        cand_label = wise["context"]["candidate_label"]
        cand_path = train_dir / ("best-ema.npz" if cand_label.startswith("best-") else "final-ema.npz")
    else:
        alpha = args.alpha if args.alpha is not None else 1.0
        cand_path = train_dir / ("best-ema.npz" if (train_dir / "best-ema.npz").is_file() else "final-ema.npz")
        cand_label = cand_path.stem

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    w0 = snapshot_params(model)
    with np.load(cand_path, allow_pickle=False) as z:
        w_ema = {k: z[k].copy() for k in w0}
    apply_params(model, {k: (1.0 - alpha) * w0[k] + alpha * w_ema[k] for k in w0})

    export_dir = args.output / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = export_dir / f"stage2-hat-{args.arch}.ckpt"
    kernel_path = export_dir / f"stage2-hat-{args.arch}-upsample-interior.npz"
    ms.save_checkpoint(model, str(ckpt_path))
    train_param_count = sum(p.size for p in model.get_parameters())

    first_lr, _ = load_pair(*val_pairs["val12"][manifest["val12_ids"][0]])
    parity, (weight, bias) = check_refold_parity_any(args.arch, model, first_lr[:64, :64], args.device, args.prior, args.groups)
    save_arrays(kernel_path, weight=weight, bias=bias)

    summary = {
        "provenance": provenance,
        "arch": args.arch,
        "alpha": alpha,
        "candidate_label": cand_label,
        "candidate_sha256": digest(cand_path),
        "train_parameters": train_param_count,
        "deploy_parameters": parity["deploy_parameters"],
        "ckpt_sha256": digest(ckpt_path),
        "kernel_sha256": digest(kernel_path),
        "refold_parity": parity,
        "completed_steps": train_log["completed_steps"],
    }
    summary_path = export_dir / "export.json"
    save_record(summary_path, summary)
    print("HAT_KD_EXPORT_COMPLETE", digest(summary_path), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cache_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--val-dir", action="append", type=Path, default=[])
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--arch", choices=("folded", "cwcab"), default="folded")
    parser.add_argument("--init-folded-ckpt", type=Path, default=None)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--mode", choices=("smoke", "train", "wiseft", "export", "all"), default="all")
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--margin", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--loss-mode", choices=("mse", "psnr_norm"), default="mse")
    parser.add_argument("--w-kd", type=float, default=1.0)
    parser.add_argument("--w-hr", type=float, default=0.20)
    parser.add_argument("--w-y-mse", type=float, default=1.0)
    parser.add_argument("--w-rgb-mse", type=float, default=0.25)
    parser.add_argument("--w-charb", type=float, default=0.01)
    parser.add_argument("--w-ssim-kd", type=float, default=0.003)
    parser.add_argument("--w-ssim-hr", type=float, default=0.002)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--candidate", choices=("best", "final"), default="best")
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args()

    if args.patch % WINDOW != 0:
        parser.error(f"--patch must be a multiple of window size {WINDOW}")

    manifest = json.loads(args.manifest.read_text())
    crop_files = discover_cache_files(args.cache_dir)
    val_pairs = None
    if args.val_dir or args.mode != "smoke":
        val_pairs, missing = locate_validation_pairs(manifest, args.val_dir)
        if args.mode != "smoke" and (missing["val12"] or missing["confirm8"]):
            parser.error(f"Missing manifest-verified validation pairs: {missing}")

    prior_hashes = verify_prior_assets(args.prior, manifest, args.groups)
    configure_device(args.device)

    repo = Path(__file__).resolve().parent
    sources = {
        name: digest(repo / name)
        for name in (
            Path(__file__).name,
            "train_drct_cwcab_stage2.py",
            "train_drct_folded_stage2.py",
            "drct_cwcab.py",
            "drct_l.py",
            "drct_polyphase_tail.py",
            "evaluate_set14.py",
            "probe_drct_fold_upsampler.py",
            "probe_drct_fused_attention.py",
        )
    }
    cache_list_sha = hashlib.sha256(
        json.dumps([[p.name, p.stat().st_size] for p in crop_files]).encode("utf-8")
    ).hexdigest()
    cache_manifest_path = args.cache_dir / "cache_manifest.json"
    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
        "arch": args.arch,
        "init_folded_ckpt_sha256": digest(args.init_folded_ckpt) if args.init_folded_ckpt else None,
        "manifest_sha256": digest(args.manifest),
        "cache_manifest_sha256": digest(cache_manifest_path) if cache_manifest_path.is_file() else None,
        "cache_count": len(crop_files),
        "cache_list_sha256": cache_list_sha,
        "prior_hashes": prior_hashes,
        "sources": sources,
        "groups": args.groups,
        "patch": args.patch,
        "margin": args.margin,
        "micro_batch": args.micro_batch,
        "accum_steps": args.accum_steps,
        "steps": args.steps,
        "warmup": args.warmup,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "loss_mode": args.loss_mode,
        "loss_weights": {
            "w_kd": args.w_kd,
            "w_hr": args.w_hr,
            "w_y_mse": args.w_y_mse,
            "w_rgb_mse": args.w_rgb_mse,
            "w_charb": args.w_charb,
            "w_ssim_kd": args.w_ssim_kd,
            "w_ssim_hr": args.w_ssim_hr,
        },
        "seed": args.seed,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_smoke(args, manifest, crop_files, val_pairs)
        return
    if args.mode in ("train", "all"):
        run_train(args, manifest, provenance, crop_files, val_pairs)
    if args.mode in ("wiseft", "all"):
        run_wiseft(args, manifest, provenance, val_pairs)
    if args.mode in ("export", "all"):
        run_export(args, manifest, provenance, val_pairs)


if __name__ == "__main__":
    main()
