"""Resumable Stage-2 training for CW-CAB + Folded DRCT-L with optional 4-view D4 Self-Ensemble Distillation."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_cwcab import DRCTFoldedCWCAB
from drct_l import DRCTLarge, WINDOW, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fold_upsampler import coefficients
from probe_drct_fused_attention import FusedWindowAttention, infer as fused_infer, prepare_masks
from region_pilot import digest, load_model
from train_div2k import load_pair
from train_drct_folded_stage2 import (
    BT601_OFFSET,
    BT601_WEIGHTS,
    DEPLOY_PARAMS_12G,
    FOLDED_TRAIN_PARAMS_12G,
    Stage2Loss,
    WISEFT_ALPHAS,
    apply_params,
    bootstrap_summary,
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
    verify_prior_assets,
)


CWCAB_TRAIN_PARAMS_12G = 23_980_143
CWCAB_DEPLOY_PARAMS_12G = 24_056_991


def _backbone_of(model):
    return model.backbone if isinstance(model, DRCTFoldedCWCAB) else model


def _load_backbone_weights(model, path: Path):
    target = _backbone_of(model)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for p in target.trainable_params():
                key = p.name[len("backbone.") :] if p.name.startswith("backbone.") else p.name
                if key not in z:
                    key = p.name
                p.set_data(ms.Tensor(z[key]))
    else:
        if isinstance(model, DRCTFoldedCWCAB):
            model.load_backbone(path)
        else:
            load_model(model, path)


def build_student(arch: str, prior_dir: Path, groups: int, init_ckpt: Path | None = None):
    if arch == "cwcab":
        model = DRCTFoldedCWCAB(groups=groups)
        expected_params = CWCAB_TRAIN_PARAMS_12G
    else:
        model = DRCTLarge(groups=groups, fold_projections=True)
        expected_params = FOLDED_TRAIN_PARAMS_12G
    if groups == 12:
        src = init_ckpt if init_ckpt is not None else (prior_dir / "teacher-folded.ckpt")
        _load_backbone_weights(model, src)
        total = sum(p.size for p in model.get_parameters())
        if total != expected_params:
            raise ValueError(f"Expected {expected_params} params for arch={arch}, got {total}")
    return model


def build_sed_teacher(prior_dir: Path, groups: int, device: str, patch: int, micro_batch: int = 1, teacher_ckpt: Path | None = None):
    teacher = DRCTLarge(groups=groups, fold_projections=True)
    if groups == 12:
        load_model(teacher, teacher_ckpt if teacher_ckpt is not None else (prior_dir / "teacher-folded.ckpt"))
    teacher.set_train(False)
    for p in teacher.get_parameters():
        p.requires_grad = False
    if device == "Ascend":
        for layer in teacher.layers:
            for block in layer.blocks:
                block.attn = FusedWindowAttention(block.attn)
        teacher.set_train(False)
        additive = shifted_mask(patch, patch)
        blocked = additive[:, None] < 0
        if micro_batch > 1:
            blocked = np.tile(blocked, (micro_batch, 1, 1, 1))
        t_mask = ms.Tensor(blocked)
    else:
        t_mask = ms.Tensor(shifted_mask(patch, patch))
    return teacher, t_mask


def predict_teacher_d4(teacher, t_mask, x_np: np.ndarray, views: int = 4) -> np.ndarray:
    """Compute 4-rotation or full 8-view D4 self-ensemble RGB prediction on NCHW float32 patch batch."""
    acc = np.zeros((x_np.shape[0], 3, 4 * x_np.shape[2], 4 * x_np.shape[3]), dtype=np.float32)
    flips = (False, True) if views == 8 else (False,)
    for flip in flips:
        xf = x_np[:, :, :, ::-1] if flip else x_np
        for rot in range(4):
            xr = np.ascontiguousarray(np.rot90(xf, k=rot, axes=(2, 3)))
            yr = teacher(ms.Tensor(xr), t_mask).asnumpy()
            yu = np.rot90(yr, k=(4 - rot) % 4, axes=(2, 3))
            if flip:
                yu = yu[:, :, :, ::-1]
            acc += yu
    return acc * np.float32(1.0 / float(4 * len(flips)))


def sample_micro_batch_np(pairs, patch_size: int, micro_batch: int, seed: int, step: int, micro_idx: int):
    inputs, targets = [], []
    for sample_idx in range(micro_batch):
        rng = np.random.default_rng([seed, step, micro_idx, sample_idx])
        lr_path, hr_path, lw, lh = pairs[int(rng.integers(len(pairs)))]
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


def predict_whole_float(model, rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    padded = reflect_pad_rgb(rgb)
    image = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
    mask = ms.Tensor(shifted_mask(*padded.shape[:2]))
    sr = model(ms.Tensor(image), mask).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    if not np.isfinite(sr).all():
        raise ValueError("Nonfinite prediction")
    return sr


def evaluate_split_model(model, split_pairs: dict[str, tuple[Path, Path]]) -> dict[str, list[float]]:
    model.set_train(False)
    scores = {}
    for img_id, (lr_path, hr_path) in split_pairs.items():
        low, high = load_pair(lr_path, hr_path)
        sr_float = predict_whole_float(model, low)
        sr_u8 = np.rint(np.clip(sr_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        psnr, ssim = metrics(Image.fromarray(high), Image.fromarray(sr_u8))
        if not np.isfinite((psnr, ssim)).all():
            raise ValueError(f"Nonfinite score on {img_id}")
        scores[img_id] = [float(psnr), float(ssim)]
    return scores


def check_refold_parity_any(arch: str, model, example_rgb: np.ndarray, device: str, prior_dir: Path, groups: int):
    h, w = example_rgb.shape[:2]
    padded = np.pad(example_rgb, ((0, (-h) % WINDOW), (0, (-w) % WINDOW), (0, 0)), mode="reflect")
    x = ms.Tensor(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0))
    mask = ms.Tensor(shifted_mask(*padded.shape[:2]))
    model.set_train(False)
    linear_out = model(x, mask).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    weight, bias = coefficients(_backbone_of(model))

    refolded = build_student(arch, prior_dir, groups)
    apply_params(refolded, snapshot_params(model))
    with tempfile.TemporaryDirectory() as tmpdir:
        kernel_tmp = Path(tmpdir) / "kernel.npz"
        np.savez(kernel_tmp, weight=weight, bias=bias)
        install_polyphase_tail(_backbone_of(refolded), kernel_tmp)
    refolded.set_train(False)
    poly_out = refolded(x, mask).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    max_float_abs = float(np.max(np.abs(linear_out - poly_out)))
    lin_u8 = np.rint(np.clip(linear_out, 0.0, 1.0) * 255.0).astype(np.int16)
    poly_u8 = np.rint(np.clip(poly_out, 0.0, 1.0) * 255.0).astype(np.int16)
    max_uint8_diff = int(np.max(np.abs(lin_u8 - poly_u8)))
    float_tol = 5e-4 if device == "Ascend" else 1e-5
    if not np.isfinite(max_float_abs) or max_float_abs > float_tol or max_uint8_diff > 1:
        raise ValueError(f"Polyphase refold parity failed: float={max_float_abs}, uint8={max_uint8_diff}")
    result = {
        "max_float_abs": max_float_abs,
        "max_uint8_diff": max_uint8_diff,
        "device": device,
        "deploy_parameters": sum(p.size for p in refolded.get_parameters()),
    }
    if device == "Ascend":
        for layer in _backbone_of(refolded).layers:
            for block in layer.blocks:
                block.attn = FusedWindowAttention(block.attn)
        refolded.set_train(False)
        masks = prepare_masks(padded.shape[:2])
        fused_u8 = fused_infer(refolded, example_rgb, masks, fused=True).astype(np.int16)
        fused_max_u8 = int(np.max(np.abs(lin_u8 - fused_u8)))
        if fused_max_u8 > 2:
            raise ValueError(f"FusedWindowAttention uint8 diff too large: {fused_max_u8}")
        result["fused_max_uint8_diff"] = fused_max_u8
    return result, (weight, bias)


def run_step(model, grad_fn, opt, params, ema_state, pairs, teacher_tuple, args, step: int):
    model.set_train(True)
    current_lr = lr_at_step(step, args.steps, args.warmup, args.lr, args.min_lr)
    ops.assign(opt.learning_rate, ms.Tensor(current_lr, ms.float32))

    accum = None
    total_loss = 0.0
    inv_accum = 1.0 / float(args.accum_steps)
    teacher, t_mask = teacher_tuple if teacher_tuple is not None else (None, None)
    for micro_idx in range(args.accum_steps):
        x_np, y_np = sample_micro_batch_np(pairs, args.patch, args.micro_batch, args.seed, step, micro_idx)
        x_t = ms.Tensor(x_np)
        y_t = ms.Tensor(y_np)
        if teacher is not None and args.sed_weight > 0.0:
            t_pred = predict_teacher_d4(teacher, t_mask, x_np, views=args.d4_views)
            t_t = ms.Tensor(t_pred)
        else:
            t_t = y_t
        val, grads = grad_fn(x_t, y_t, t_t)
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


def make_grad_fn(model, loss_fn, mask, sed_weight: float, opt_params):
    y_weights = loss_fn.y_weights
    y_offset = loss_fn.y_offset

    def objective(x, target, teacher_rgb):
        pred = model(x, mask)
        loss = loss_fn(pred, target)
        if sed_weight > 0.0:
            p_y = y_offset + ops.sum(pred[:, :, 4:-4, 4:-4] * y_weights, dim=1, keepdim=True)
            t_y = y_offset + ops.sum(teacher_rgb[:, :, 4:-4, 4:-4] * y_weights, dim=1, keepdim=True)
            loss = loss + ops.mean((p_y - t_y) ** 2) * sed_weight
        return loss

    return ms.value_and_grad(objective, None, opt_params)


def run_smoke(args, manifest, train_pairs, val_pairs):
    work = args.output / "smoke"
    work.mkdir(parents=True, exist_ok=True)
    loss_fn = Stage2Loss(args.w_y_mse, args.w_rgb_mse, args.w_ssim, args.w_l1)

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    init_state = snapshot_params(model)
    first_val_id = manifest["val12_ids"][0]
    first_lr, _ = load_pair(*val_pairs["val12"][first_val_id])
    crop_lr = first_lr[:32, :32]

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
    grad_fn = make_grad_fn(model, loss_fn, mask, args.sed_weight, opt.parameters)
    teacher_tuple = (
        build_sed_teacher(args.prior, args.groups, args.device, args.patch, args.micro_batch, args.teacher_ckpt)
        if args.sed_weight > 0.0
        else None
    )

    ema_state = {k: v.copy() for k, v in init_state.items()}
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.steps = 2
    smoke_args.warmup = 1

    reset_peak_memory(args.device)
    x0_np, y0_np = sample_micro_batch_np(train_pairs, args.patch, args.micro_batch, args.seed, 0, 0)
    t0_np = predict_teacher_d4(*teacher_tuple, x0_np, views=args.d4_views) if teacher_tuple is not None else y0_np
    _, g0 = grad_fn(ms.Tensor(x0_np), ms.Tensor(y0_np), ms.Tensor(t0_np))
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
    if args.arch == "cwcab":
        required_groups["bridges_expand_step0"] = any("bridges." in k and ".expand." in k and v > 0 for k, v in grad_norms.items())
    if not all(required_groups.values()):
        raise ValueError(f"Missing nonzero gradients at step 0: {required_groups}")

    loss0, lr0 = run_step(model, grad_fn, opt, params, ema_state, train_pairs, teacher_tuple, smoke_args, 0)
    if args.arch == "cwcab":
        x1_np, y1_np = sample_micro_batch_np(train_pairs, args.patch, args.micro_batch, args.seed, 1, 0)
        t1_np = predict_teacher_d4(*teacher_tuple, x1_np, views=args.d4_views) if teacher_tuple is not None else y1_np
        _, g1 = grad_fn(ms.Tensor(x1_np), ms.Tensor(y1_np), ms.Tensor(t1_np))
        g1_norms = {p.name: float(np.linalg.norm(g.asnumpy())) for p, g in zip(params, g1)}
        required_groups["bridges_conv_gate_step1"] = any(
            "bridges." in k and (".conv1." in k or ".gate_fc" in k) and v > 0 for k, v in g1_norms.items()
        )
        if not required_groups["bridges_conv_gate_step1"]:
            raise ValueError(f"Missing nonzero bridge conv/gate gradients at step 1: {required_groups}")
    resume_path = work / "smoke-resume.npz"
    state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
    state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
    for idx, s in enumerate(optimizer_state(opt)):
        state_arrays[f"o__{idx}"] = s.asnumpy()
    save_arrays(resume_path, step=np.array([1], dtype=np.int64), **state_arrays)

    loss1_direct, lr1 = run_step(model, grad_fn, opt, params, ema_state, train_pairs, teacher_tuple, smoke_args, 1)
    direct_params = snapshot_params(model)
    direct_ema = {k: v.copy() for k, v in ema_state.items()}

    model_r = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    params_r = model_r.trainable_params()
    for p in params_r:
        p.requires_grad = True
    opt_r = nn.Adam(params_r, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    grad_fn_r = make_grad_fn(model_r, loss_fn, mask, args.sed_weight, opt_r.parameters)
    with np.load(resume_path, allow_pickle=False) as z:
        apply_params(model_r, {p.name: z[f"p__{p.name}"] for p in params_r})
        ema_r = {p.name: z[f"e__{p.name}"].copy() for p in params_r}
        for idx, s in enumerate(optimizer_state(opt_r)):
            s.set_data(ms.Tensor(z[f"o__{idx}"]))
    loss1_resumed, _ = run_step(model_r, grad_fn_r, opt_r, params_r, ema_r, train_pairs, teacher_tuple, smoke_args, 1)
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
        "sed_weight": args.sed_weight,
        "d4_views": args.d4_views,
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
    print("CWCAB_STAGE2_SMOKE_COMPLETE", digest(work / "smoke.json"), flush=True)
    return summary


def run_train(args, manifest, provenance, train_pairs, val_pairs):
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
            print("CWCAB_STAGE2_TRAIN_ALREADY_COMPLETE", digest(training_json), flush=True)
            return saved

    model = build_student(args.arch, args.prior, args.groups, args.init_folded_ckpt)
    init_state = snapshot_params(model)
    params = model.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    loss_fn = Stage2Loss(args.w_y_mse, args.w_rgb_mse, args.w_ssim, args.w_l1)
    mask = ms.Tensor(shifted_mask(args.patch, args.patch))
    grad_fn = make_grad_fn(model, loss_fn, mask, args.sed_weight, opt.parameters)
    teacher_tuple = (
        build_sed_teacher(args.prior, args.groups, args.device, args.patch, args.micro_batch, args.teacher_ckpt)
        if args.sed_weight > 0.0
        else None
    )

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
        print("CWCAB_STAGE2_RESUMED", start_step, flush=True)
    else:
        zero_scores = evaluate_split_model(model, val_pairs["val12"])
        zero_mean = mean_metrics(zero_scores)
        log["val12_zero"] = {"rows": zero_scores, "mean": zero_mean}
        log["best_val12_step"] = 0
        log["best_val12_mean"] = zero_mean
        save_arrays(best_ema_path, **init_state)
        print("CWCAB_STAGE2_VAL12_ZERO", zero_mean, flush=True)

    reset_peak_memory(args.device)
    tick = perf_counter()
    for step in range(start_step, args.steps):
        loss_val, current_lr = run_step(model, grad_fn, opt, params, ema_state, train_pairs, teacher_tuple, args, step)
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
            zero_mean = log["val12_zero"]["mean"]
            log["val12_history"].append({
                "step": completed,
                "mean": eval_mean,
                "delta_vs_zero": [eval_mean[0] - zero_mean[0], eval_mean[1] - zero_mean[1]],
                "rows": eval_rows,
            })
            best_mean = log["best_val12_mean"]
            better_psnr = eval_mean[0] > best_mean[0]
            ssim_ok = eval_mean[1] >= zero_mean[1]
            if (better_psnr and ssim_ok) or (log["best_val12_step"] == 0 and better_psnr and eval_mean[1] >= zero_mean[1] - 1e-4):
                log["best_val12_step"] = completed
                log["best_val12_mean"] = eval_mean
                save_arrays(best_ema_path, **ema_state)
            print("CWCAB_STAGE2_VAL12", completed, eval_mean, "delta=", [eval_mean[0] - zero_mean[0], eval_mean[1] - zero_mean[1]], flush=True)

        if completed % args.save_every == 0 or completed == args.steps:
            sync_device(args.device)
            log["train_seconds"] += perf_counter() - tick
            log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], peak_memory_bytes(args.device))
            state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
            state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
            for idx, s in enumerate(optimizer_state(opt)):
                state_arrays[f"o__{idx}"] = s.asnumpy()
            save_arrays(resume_path, step=np.array([completed], dtype=np.int64), log=json.dumps(log), **state_arrays)
            print("CWCAB_STAGE2_TRAIN", completed, f"{loss_val:.6f}", f"{current_lr:.3e}", f"{log['train_seconds']:.1f}s", flush=True)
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
    print("CWCAB_STAGE2_TRAIN_COMPLETE", digest(training_json), flush=True)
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
        print("CWCAB_WISEFT_VAL12", key, mean_metrics(record["val12"][key]), flush=True)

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
        print("CWCAB_WISEFT_CONFIRM8", key, mean_metrics(record["confirm8"][key]), flush=True)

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
    print("CWCAB_STAGE2_WISEFT_COMPLETE", digest(out_path), json.dumps(record["selection"], ensure_ascii=False), flush=True)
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
    ckpt_path = export_dir / f"stage2-{args.arch}.ckpt"
    kernel_path = export_dir / f"stage2-{args.arch}-upsample-interior.npz"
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
    summary_path = export_dir / "export-summary.json"
    save_record(summary_path, summary)
    print("CWCAB_STAGE2_EXPORT_COMPLETE", digest(summary_path), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-dir", action="append", type=Path, required=True)
    parser.add_argument("--val-dir", action="append", type=Path, default=[])
    parser.add_argument("--device", choices=("CPU", "Ascend"), default="Ascend")
    parser.add_argument("--mode", choices=("inputs", "smoke", "train", "wiseft", "export", "all"), default="all")
    parser.add_argument("--arch", choices=("cwcab", "folded"), default="cwcab")
    parser.add_argument("--init-folded-ckpt", type=Path, default=None)
    parser.add_argument("--teacher-ckpt", type=Path, default=None, help="Optional folded checkpoint for Born-Again D4-SED teacher")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--w-y-mse", type=float, default=1.0)
    parser.add_argument("--w-rgb-mse", type=float, default=0.5)
    parser.add_argument("--w-ssim", type=float, default=0.002)
    parser.add_argument("--w-l1", type=float, default=0.0)
    parser.add_argument("--sed-weight", type=float, default=0.25)
    parser.add_argument("--d4-views", type=int, choices=(4, 8), default=4)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=120621)
    parser.add_argument("--candidate", choices=("best", "final"), default="best")
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args()

    if args.patch % WINDOW != 0:
        parser.error(f"--patch must be a multiple of window size {WINDOW}")

    manifest = json.loads(args.manifest.read_text())
    excluded = set(manifest["val12_ids"]) | set(manifest["confirm8_ids"])
    train_pairs, per_root_counts = discover_training_pairs(args.train_dir, excluded, args.patch)
    val_roots = list(dict.fromkeys([*args.val_dir, *args.train_dir]))
    val_pairs, missing = locate_validation_pairs(manifest, val_roots)
    prior_hashes = verify_prior_assets(args.prior, manifest, args.groups)

    if args.mode == "inputs":
        print(json.dumps({
            "train_pairs_total": len(train_pairs),
            "train_pairs_per_root": per_root_counts,
            "missing_val12": missing["val12"],
            "missing_confirm8": missing["confirm8"],
            "prior_hashes": prior_hashes,
        }, indent=2))
        return

    if missing["val12"] or missing["confirm8"]:
        parser.error(f"Missing manifest-verified validation pairs: {missing}")

    configure_device(args.device)
    repo = Path(__file__).resolve().parent
    sources = {
        name: digest(repo / name)
        for name in (
            Path(__file__).name,
            "drct_cwcab.py",
            "train_drct_folded_stage2.py",
            "drct_l.py",
            "drct_polyphase_tail.py",
            "evaluate_set14.py",
            "probe_drct_fold_upsampler.py",
            "probe_drct_fused_attention.py",
        )
    }
    train_list_sha = hashlib.sha256(
        json.dumps([[p[0].name, p[1].name, p[2], p[3]] for p in train_pairs]).encode("utf-8")
    ).hexdigest()
    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
        "arch": args.arch,
        "init_folded_ckpt_sha256": digest(args.init_folded_ckpt) if args.init_folded_ckpt else None,
        "manifest_sha256": digest(args.manifest),
        "prior_hashes": prior_hashes,
        "sources": sources,
        "train_pairs_count": len(train_pairs),
        "train_list_sha256": train_list_sha,
        "groups": args.groups,
        "patch": args.patch,
        "micro_batch": args.micro_batch,
        "accum_steps": args.accum_steps,
        "steps": args.steps,
        "warmup": args.warmup,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "grad_clip": args.grad_clip,
        "ema_decay": args.ema_decay,
        "sed_weight": args.sed_weight,
        "d4_views": args.d4_views,
        "loss_weights": {
            "w_y_mse": args.w_y_mse,
            "w_rgb_mse": args.w_rgb_mse,
            "w_ssim": args.w_ssim,
            "w_l1": args.w_l1,
        },
        "seed": args.seed,
    }

    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        run_smoke(args, manifest, train_pairs, val_pairs)
        return
    if args.mode in ("train", "all"):
        run_train(args, manifest, provenance, train_pairs, val_pairs)
    if args.mode in ("wiseft", "all"):
        run_wiseft(args, manifest, provenance, val_pairs)
    if args.mode in ("export", "all"):
        run_export(args, manifest, provenance, val_pairs)


if __name__ == "__main__":
    main()
