"""Resumable Stage-2 fine-tuning, EMA, WiSE-FT interpolation, and polyphase refolding for folded DRCT-L."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, predict_drct_float, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fold_upsampler import coefficients
from probe_drct_fused_attention import FusedWindowAttention, infer as fused_infer, prepare_masks
from region_pilot import digest, load_model
from train_div2k import load_pair


FOLDED_TRAIN_PARAMS_12G = 23_488_191
DEPLOY_PARAMS_12G = 23_565_039
WISEFT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BT601_WEIGHTS = np.array([65.481, 128.553, 24.966], dtype=np.float32) / np.float32(255.0)
BT601_OFFSET = np.float32(16.0 / 255.0)


def save_arrays(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(path)


def configure_device(device: str):
    if device == "Ascend":
        ms.set_context(
            device_target="Ascend",
            mode=ms.PYNATIVE_MODE,
            ascend_config={
                "precision_mode": "must_keep_origin_dtype",
                "conv_allow_hf32": False,
                "matmul_allow_hf32": False,
            },
        )
    else:
        ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)


def sync_device(device: str):
    if device == "Ascend":
        ms.runtime.synchronize()


def reset_peak_memory(device: str):
    if device == "Ascend":
        ms.runtime.reset_peak_memory_stats()


def peak_memory_bytes(device: str) -> int:
    if device == "Ascend":
        return int(ms.runtime.max_memory_allocated())
    return 0


def build_gaussian_window(sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    g1 = np.exp(-0.5 * (ax / sigma) ** 2)
    g1 /= g1.sum()
    return np.outer(g1, g1).astype(np.float32)


class Stage2Loss(nn.Cell):
    """Exact shaved PSNR-Y MSE + RGB MSE + differentiable Gaussian SSIM-Y (+ optional L1 & multi-scale HF MSE)."""

    def __init__(self, w_y_mse=1.0, w_rgb_mse=0.5, w_ssim=0.002, w_l1=0.0, w_hf_mse=0.0):
        super().__init__()
        self.w_y_mse = float(w_y_mse)
        self.w_rgb_mse = float(w_rgb_mse)
        self.w_ssim = float(w_ssim)
        self.w_l1 = float(w_l1)
        self.w_hf_mse = float(w_hf_mse)
        self.y_weights = ms.Tensor(BT601_WEIGHTS.reshape(1, 3, 1, 1))
        self.y_offset = ms.Tensor(float(BT601_OFFSET), ms.float32)
        kernel = build_gaussian_window()[None, None]
        self.ssim_conv = nn.Conv2d(1, 1, 11, pad_mode="valid", has_bias=False, weight_init=ms.Tensor(kernel))
        self.ssim_conv.weight.requires_grad = False
        box3 = np.full((1, 1, 3, 3), 1.0 / 9.0, dtype=np.float32)
        box7 = np.full((1, 1, 7, 7), 1.0 / 49.0, dtype=np.float32)
        self.lp3_conv = nn.Conv2d(1, 1, 3, pad_mode="valid", has_bias=False, weight_init=ms.Tensor(box3))
        self.lp7_conv = nn.Conv2d(1, 1, 7, pad_mode="valid", has_bias=False, weight_init=ms.Tensor(box7))
        self.lp3_conv.weight.requires_grad = False
        self.lp7_conv.weight.requires_grad = False
        self.c1 = 0.01 ** 2
        self.c2 = 0.03 ** 2

    def to_y(self, rgb):
        return self.y_offset + ops.sum(rgb * self.y_weights, dim=1, keepdim=True)

    def ssim_y(self, pred_y, target_y):
        mu_p = self.ssim_conv(pred_y)
        mu_t = self.ssim_conv(target_y)
        mu_p2 = mu_p * mu_p
        mu_t2 = mu_t * mu_t
        mu_pt = mu_p * mu_t
        var_p = self.ssim_conv(pred_y * pred_y) - mu_p2
        var_t = self.ssim_conv(target_y * target_y) - mu_t2
        cov = self.ssim_conv(pred_y * target_y) - mu_pt
        num = (2.0 * mu_pt + self.c1) * (2.0 * cov + self.c2)
        den = (mu_p2 + mu_t2 + self.c1) * (var_p + var_t + self.c2)
        return ops.mean(num / den)

    def hf_subband_mse(self, pred_y, target_y):
        """Multi-scale frequency-factorized high-pass MSE (fine 1-3px + mid-high 3-7px subbands)."""
        p_c = pred_y[:, :, 3:-3, 3:-3]
        t_c = target_y[:, :, 3:-3, 3:-3]
        lp3_p = self.lp3_conv(pred_y[:, :, 2:-2, 2:-2])
        lp3_t = self.lp3_conv(target_y[:, :, 2:-2, 2:-2])
        lp7_p = self.lp7_conv(pred_y)
        lp7_t = self.lp7_conv(target_y)
        h1_diff = (p_c - lp3_p) - (t_c - lp3_t)
        h2_diff = (lp3_p - lp7_p) - (lp3_t - lp7_t)
        return 0.5 * ops.mean(h1_diff * h1_diff) + 0.5 * ops.mean(h2_diff * h2_diff)

    def construct(self, pred, target):
        p = pred[:, :, 4:-4, 4:-4]
        t = target[:, :, 4:-4, 4:-4]
        py = self.to_y(p)
        ty = self.to_y(t)
        loss = ops.mean((py - ty) ** 2) * self.w_y_mse
        if self.w_rgb_mse > 0:
            loss = loss + ops.mean((p - t) ** 2) * self.w_rgb_mse
        if self.w_hf_mse > 0:
            loss = loss + self.hf_subband_mse(py, ty) * self.w_hf_mse
        if self.w_ssim > 0:
            loss = loss + (1.0 - self.ssim_y(py, ty)) * self.w_ssim
        if self.w_l1 > 0:
            loss = loss + ops.mean(ops.abs(p - t)) * self.w_l1
        return loss


def _match_lr_file(lr_dir: Path, stem: str):
    for suffix in ("x4.png", ".png"):
        cand = lr_dir / f"{stem}{suffix}"
        if cand.is_file():
            return cand
    return None


def discover_training_pairs(train_dirs, excluded_ids, min_lr_size):
    """Discover (lr_path, hr_path) across DIV2K/Flickr2K/generic layouts, excluding validation IDs."""
    candidate_subpairs = (
        ("DIV2K_train_LR_bicubic/X4", "DIV2K_train_HR"),
        ("Flickr2K_LR_bicubic/X4", "Flickr2K_HR"),
        ("LR_bicubic/X4", "HR"),
    )
    discovered = []
    per_root_counts = {}
    seen_keys = set()
    for root in train_dirs:
        root = root.resolve()
        if not root.exists():
            raise FileNotFoundError(f"Training directory not found: {root}")
        matched_here = 0
        subpairs_found = False
        for lr_rel, hr_rel in candidate_subpairs:
            lr_dir = root / lr_rel
            hr_dir = root / hr_rel
            if not (lr_dir.is_dir() and hr_dir.is_dir()):
                continue
            subpairs_found = True
            for hr_path in sorted(hr_dir.glob("*.png")):
                stem = hr_path.stem
                if stem in excluded_ids:
                    continue
                lr_path = _match_lr_file(lr_dir, stem)
                if lr_path is None:
                    continue
                with Image.open(lr_path) as low_img, Image.open(hr_path) as high_img:
                    lw, lh = low_img.size
                    hw, hh = high_img.size
                if (hw, hh) != (4 * lw, 4 * lh):
                    raise ValueError(f"Misaligned training pair: {lr_path} ({lw}x{lh}) vs {hr_path} ({hw}x{hh})")
                if min(lw, lh) < min_lr_size:
                    continue
                key = (str(lr_path), str(hr_path))
                if key not in seen_keys:
                    seen_keys.add(key)
                    discovered.append((lr_path, hr_path, lw, lh))
                    matched_here += 1
        if not subpairs_found:
            raise ValueError(f"No recognized HR/LR subdirectories in {root}")
        per_root_counts[str(root)] = matched_here
    if not discovered:
        raise ValueError("No eligible training pairs discovered")
    return discovered, per_root_counts


def locate_validation_pairs(manifest: dict, search_roots: list[Path]):
    """Find manifest-verified val12 and confirm8 pairs across search roots."""
    resolved = {"val12": {}, "confirm8": {}}
    missing = {"val12": [], "confirm8": []}
    for split in ("val12", "confirm8"):
        for img_id, spec in manifest[split].items():
            lr_found = None
            hr_found = None
            for root in search_roots:
                cand_lr = root / spec["lr_rel"]
                if lr_found is None and cand_lr.is_file() and digest(cand_lr) == spec["lr_sha256"]:
                    lr_found = cand_lr
                cand_hr = root / spec["hr_rel"]
                if hr_found is None and cand_hr.is_file() and digest(cand_hr) == spec["hr_sha256"]:
                    hr_found = cand_hr
                if lr_found is not None and hr_found is not None:
                    break
            if lr_found is None or hr_found is None:
                missing[split].append(img_id)
            else:
                resolved[split][img_id] = (lr_found, hr_found)
    return resolved, missing


def verify_prior_assets(prior_dir: Path, manifest: dict, groups: int):
    if groups != 12:
        return {}
    folded_path = prior_dir / "teacher-folded.ckpt"
    kernel_path = prior_dir / "kit" / "upsample-interior.npz"
    expected = manifest["frozen_assets"]
    hashes = {
        "teacher-folded.ckpt": digest(folded_path),
        "kit/upsample-interior.npz": digest(kernel_path),
    }
    for key, actual in hashes.items():
        if actual != expected[key]:
            raise ValueError(f"{key} checksum mismatch: {actual} != {expected[key]}")
    return hashes


def create_model(prior_dir: Path, groups: int) -> DRCTLarge:
    model = DRCTLarge(groups=groups, fold_projections=True)
    if groups == 12:
        load_model(model, prior_dir / "teacher-folded.ckpt")
        total = sum(p.size for p in model.get_parameters())
        if total != FOLDED_TRAIN_PARAMS_12G:
            raise ValueError(f"Expected {FOLDED_TRAIN_PARAMS_12G} folded training params, got {total}")
    return model


def snapshot_params(model: nn.Cell) -> dict[str, np.ndarray]:
    return {p.name: p.asnumpy().copy() for p in model.trainable_params()}


def apply_params(model: nn.Cell, state: dict[str, np.ndarray]):
    for p in model.trainable_params():
        p.set_data(ms.Tensor(state[p.name]))


def _lr_gradient_energy(lr_crop: np.ndarray) -> float:
    """Measure local luminance edge/texture complexity of an LR crop for hard-patch mining."""
    y = (
        lr_crop[:, :, 0].astype(np.float32) * 0.256788
        + lr_crop[:, :, 1].astype(np.float32) * 0.504129
        + lr_crop[:, :, 2].astype(np.float32) * 0.097906
    )
    dx = np.abs(y[:, 1:] - y[:, :-1]).mean()
    dy = np.abs(y[1:, :] - y[:-1, :]).mean()
    return float(dx + dy)


def sample_micro_batch(
    pairs,
    patch_size: int,
    micro_batch: int,
    seed: int,
    step: int,
    micro_idx: int,
    hard_patch_k: int = 1,
):
    inputs, targets = [], []
    for sample_idx in range(micro_batch):
        rng = np.random.default_rng([seed, step, micro_idx, sample_idx])
        if hard_patch_k <= 1:
            lr_path, hr_path, lw, lh = pairs[int(rng.integers(len(pairs)))]
            low, high = load_pair(lr_path, hr_path)
            y = int(rng.integers(lh - patch_size + 1))
            x = int(rng.integers(lw - patch_size + 1))
            lr_crop = low[y : y + patch_size, x : x + patch_size]
            hr_crop = high[4 * y : 4 * (y + patch_size), 4 * x : 4 * (x + patch_size)]
        else:
            best_score = -1.0
            best_cand = None
            for _ in range(hard_patch_k):
                lr_path, hr_path, lw, lh = pairs[int(rng.integers(len(pairs)))]
                y = int(rng.integers(lh - patch_size + 1))
                x = int(rng.integers(lw - patch_size + 1))
                with Image.open(lr_path) as lr_img:
                    low = np.asarray(lr_img.convert("RGB"))
                cand_lr = low[y : y + patch_size, x : x + patch_size]
                score = _lr_gradient_energy(cand_lr)
                if score > best_score:
                    best_score = score
                    best_cand = (cand_lr, hr_path, y, x)
            lr_crop, hr_path, y, x = best_cand
            with Image.open(hr_path) as hr_img:
                high = np.asarray(hr_img.convert("RGB"))
            hr_crop = high[4 * y : 4 * (y + patch_size), 4 * x : 4 * (x + patch_size)]
        rot = int(rng.integers(4))
        flip = bool(rng.integers(2))
        lr_aug = np.rot90(lr_crop, rot)
        hr_aug = np.rot90(hr_crop, rot)
        if flip:
            lr_aug = lr_aug[:, ::-1]
            hr_aug = hr_aug[:, ::-1]
        inputs.append(lr_aug)
        targets.append(hr_aug)
    x_t = ms.Tensor(np.ascontiguousarray(np.stack(inputs).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0))
    y_t = ms.Tensor(np.ascontiguousarray(np.stack(targets).transpose(0, 3, 1, 2), dtype=np.float32) / np.float32(255.0))
    return x_t, y_t


def lr_at_step(step: int, total_steps: int, warmup: int, peak_lr: float, min_lr: float) -> float:
    if warmup > 0 and step < warmup:
        return peak_lr * float(step + 1) / float(warmup)
    if total_steps <= warmup:
        return min_lr
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def optimizer_state(opt):
    return (*opt.moment1, *opt.moment2, opt.global_step, opt.beta1_power, opt.beta2_power)


def evaluate_split(model: DRCTLarge, split_pairs: dict[str, tuple[Path, Path]]) -> dict[str, list[float]]:
    model.set_train(False)
    scores = {}
    for img_id, (lr_path, hr_path) in split_pairs.items():
        low, high = load_pair(lr_path, hr_path)
        sr_float = predict_drct_float(model, low)
        sr_u8 = np.rint(np.clip(sr_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        psnr, ssim = metrics(Image.fromarray(high), Image.fromarray(sr_u8))
        if not np.isfinite((psnr, ssim)).all():
            raise ValueError(f"Nonfinite score on {img_id}")
        scores[img_id] = [float(psnr), float(ssim)]
    return scores


def mean_metrics(rows: dict[str, list[float]]) -> list[float]:
    arr = np.array(list(rows.values()), dtype=np.float64)
    return [float(arr[:, 0].mean()), float(arr[:, 1].mean())]


def run_step(model, loss_fn, grad_fn, opt, params, ema_state, pairs, mask, args, step: int):
    model.set_train(True)
    current_lr = lr_at_step(step, args.steps, args.warmup, args.lr, args.min_lr)
    ops.assign(opt.learning_rate, ms.Tensor(current_lr, ms.float32))

    accum = None
    total_loss = 0.0
    inv_accum = 1.0 / float(args.accum_steps)
    hard_k = int(getattr(args, "hard_patch_k", 1))
    for micro_idx in range(args.accum_steps):
        x_t, y_t = sample_micro_batch(pairs, args.patch, args.micro_batch, args.seed, step, micro_idx, hard_k)
        val, grads = grad_fn(x_t, y_t)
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


def check_refold_parity(model: DRCTLarge, example_rgb: np.ndarray, device: str):
    """Verify refolding the trained linear upsampler into 5x5 PolyphaseTail preserves outputs."""
    import tempfile

    h, w = example_rgb.shape[:2]
    padded = np.pad(example_rgb, ((0, (-h) % WINDOW), (0, (-w) % WINDOW), (0, 0)), mode="reflect")
    x = ms.Tensor(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0))
    mask = ms.Tensor(shifted_mask(*padded.shape[:2]))
    model.set_train(False)
    linear_out = model(x, mask).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    weight, bias = coefficients(model)
    refolded = DRCTLarge(groups=len(model.layers), fold_projections=True)
    apply_params(refolded, snapshot_params(model))
    with tempfile.TemporaryDirectory() as tmpdir:
        kernel_tmp = Path(tmpdir) / "kernel.npz"
        np.savez(kernel_tmp, weight=weight, bias=bias)
        install_polyphase_tail(refolded, kernel_tmp)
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
        for layer in refolded.layers:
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


def run_smoke(args, manifest, train_pairs, val_pairs):
    work = args.output / "smoke"
    work.mkdir(parents=True, exist_ok=True)
    loss_fn = Stage2Loss(args.w_y_mse, args.w_rgb_mse, args.w_ssim, args.w_l1, args.w_hf_mse)

    # 1. Differentiable SSIM-Y parity against evaluate_set14.metrics on uint8-valued float tensors.
    rng = np.random.default_rng(12345)
    a_u8 = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    b_u8 = np.clip(a_u8.astype(np.int16) + rng.integers(-12, 13, (64, 64, 3)), 0, 255).astype(np.uint8)
    _, expected_ssim = metrics(Image.fromarray(a_u8), Image.fromarray(b_u8))
    ta = ms.Tensor(a_u8.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0))[:, :, 4:-4, 4:-4]
    tb = ms.Tensor(b_u8.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0))[:, :, 4:-4, 4:-4]
    actual_ssim = float(loss_fn.ssim_y(loss_fn.to_y(ta), loss_fn.to_y(tb)).asnumpy())
    ssim_diff = abs(expected_ssim - actual_ssim)
    ssim_tol = 1e-4 if args.device == "Ascend" else 1e-5
    if ssim_diff >= ssim_tol:
        raise ValueError(f"SSIM parity failed: {ssim_diff}")

    # 2. Dynamic LR verification on a tiny Adam parameter.
    probe_p = ms.Parameter(ms.Tensor([1.0, 2.0], ms.float32), name="lr_probe")
    probe_opt = nn.Adam([probe_p], learning_rate=0.1, beta1=0.9, beta2=0.99, eps=1e-8)
    probe_opt((ms.Tensor([1.0, 1.0], ms.float32),))
    delta_high = float(np.abs(probe_p.asnumpy()[0] - 1.0))
    probe_p2 = ms.Parameter(ms.Tensor([1.0, 2.0], ms.float32), name="lr_probe2")
    probe_opt2 = nn.Adam([probe_p2], learning_rate=0.1, beta1=0.9, beta2=0.99, eps=1e-8)
    ops.assign(probe_opt2.learning_rate, ms.Tensor(0.01, ms.float32))
    probe_opt2((ms.Tensor([1.0, 1.0], ms.float32),))
    delta_low = float(np.abs(probe_p2.asnumpy()[0] - 1.0))
    lr_ratio = delta_high / max(delta_low, 1e-12)
    if abs(lr_ratio - 10.0) > 1e-3:
        raise ValueError(f"Dynamic LR assignment failed: ratio={lr_ratio}")

    # 3. Zero-step parity & 2-step gradient-accumulated training + resume + refold check.
    model = create_model(args.prior, args.groups)
    init_state = snapshot_params(model)
    first_val_id = manifest["val12_ids"][0]
    first_lr, _ = load_pair(*val_pairs["val12"][first_val_id])
    crop_lr = first_lr[:32, :32]
    zero_parity, _ = check_refold_parity(model, crop_lr, args.device)

    params = model.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    mask = ms.Tensor(shifted_mask(args.patch, args.patch))

    def objective(x, target):
        return loss_fn(model(x, mask), target)

    grad_fn = ms.value_and_grad(objective, None, opt.parameters)
    ema_state = {k: v.copy() for k, v in init_state.items()}
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.steps = 2
    smoke_args.warmup = 1

    reset_peak_memory(args.device)
    # Check gradient routing on step 0 micro 0.
    x0, y0 = sample_micro_batch(train_pairs, args.patch, args.micro_batch, args.seed, 0, 0, args.hard_patch_k)
    v0, g0 = grad_fn(x0, y0)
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
        raise ValueError(f"Missing nonzero gradients in required groups: {required_groups}")

    loss0, lr0 = run_step(model, loss_fn, grad_fn, opt, params, ema_state, train_pairs, mask, smoke_args, 0)
    # Save resume checkpoint after step 0.
    resume_path = work / "smoke-resume.npz"
    state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
    state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
    for idx, s in enumerate(optimizer_state(opt)):
        state_arrays[f"o__{idx}"] = s.asnumpy()
    save_arrays(resume_path, step=np.array([1], dtype=np.int64), **state_arrays)

    # Run step 1 directly.
    loss1_direct, lr1 = run_step(model, loss_fn, grad_fn, opt, params, ema_state, train_pairs, mask, smoke_args, 1)
    direct_params = snapshot_params(model)
    direct_ema = {k: v.copy() for k, v in ema_state.items()}

    # Reload step-0 state into fresh model + optimizer and re-run step 1.
    model_r = create_model(args.prior, args.groups)
    params_r = model_r.trainable_params()
    for p in params_r:
        p.requires_grad = True
    opt_r = nn.Adam(params_r, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)

    def objective_r(x, target):
        return loss_fn(model_r(x, mask), target)

    grad_fn_r = ms.value_and_grad(objective_r, None, opt_r.parameters)
    with np.load(resume_path, allow_pickle=False) as z:
        apply_params(model_r, {p.name: z[f"p__{p.name}"] for p in params_r})
        ema_r = {p.name: z[f"e__{p.name}"].copy() for p in params_r}
        for idx, s in enumerate(optimizer_state(opt_r)):
            s.set_data(ms.Tensor(z[f"o__{idx}"]))
    loss1_resumed, _ = run_step(model_r, loss_fn, grad_fn_r, opt_r, params_r, ema_r, train_pairs, mask, smoke_args, 1)
    resumed_params = snapshot_params(model_r)
    resume_max_param_diff = max(float(np.max(np.abs(direct_params[k] - resumed_params[k]))) for k in direct_params)
    resume_max_ema_diff = max(float(np.max(np.abs(direct_ema[k] - ema_r[k]))) for k in direct_ema)
    resume_tol = 1e-5 if args.device == "Ascend" else 1e-6
    if abs(loss1_direct - loss1_resumed) > resume_tol or resume_max_param_diff > resume_tol or resume_max_ema_diff > resume_tol:
        raise ValueError(
            f"Resume parity failed: loss_diff={abs(loss1_direct - loss1_resumed)}, "
            f"param_diff={resume_max_param_diff}, ema_diff={resume_max_ema_diff}"
        )

    # Check polyphase refold after EMA training updates.
    apply_params(model, direct_ema)
    trained_parity, _ = check_refold_parity(model, crop_lr, args.device)
    sync_device(args.device)
    peak_bytes = peak_memory_bytes(args.device)

    summary = {
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "trainable_parameters": sum(p.size for p in params),
        "ssim_parity": {"expected": float(expected_ssim), "actual": actual_ssim, "abs_diff": float(ssim_diff)},
        "dynamic_lr_check": {"delta_high": delta_high, "delta_low": delta_low, "ratio": lr_ratio},
        "gradient_routing": required_groups,
        "zero_step_refold_parity": zero_parity,
        "trained_ema_refold_parity": trained_parity,
        "steps": {"step0_loss": loss0, "step0_lr": lr0, "step1_loss_direct": loss1_direct, "step1_loss_resumed": loss1_resumed, "step1_lr": lr1},
        "resume_parity": {
            "loss_abs_diff": abs(loss1_direct - loss1_resumed),
            "max_param_abs_diff": resume_max_param_diff,
            "max_ema_abs_diff": resume_max_ema_diff,
        },
        "peak_allocated_bytes": peak_bytes,
    }
    save_record(work / "smoke.json", summary)
    print("STAGE2_SMOKE_COMPLETE", digest(work / "smoke.json"), flush=True)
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
            raise ValueError("Existing training.json belongs to another protocol/provenance")
        if saved.get("completed_steps") == args.steps and digest(final_ema_path) == saved.get("final_ema_sha256"):
            print("STAGE2_TRAIN_ALREADY_COMPLETE", digest(training_json), flush=True)
            return saved

    model = create_model(args.prior, args.groups)
    if getattr(args, "init_npz", None) is not None:
        with np.load(args.init_npz, allow_pickle=False) as z:
            apply_params(model, {p.name: z[p.name].copy() for p in model.trainable_params()})
        print("STAGE2_INIT_FROM", str(args.init_npz), digest(args.init_npz), flush=True)
    init_state = snapshot_params(model)
    params = model.trainable_params()
    for p in params:
        p.requires_grad = True
    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    loss_fn = Stage2Loss(args.w_y_mse, args.w_rgb_mse, args.w_ssim, args.w_l1, args.w_hf_mse)
    mask = ms.Tensor(shifted_mask(args.patch, args.patch))

    def objective(x, target):
        return loss_fn(model(x, mask), target)

    grad_fn = ms.value_and_grad(objective, None, opt.parameters)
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
                raise ValueError("Existing resume.npz belongs to another protocol/provenance")
            start_step = int(z["step"][0])
            log = saved_log
            apply_params(model, {p.name: z[f"p__{p.name}"] for p in params})
            ema_state = {p.name: z[f"e__{p.name}"].copy() for p in params}
            for idx, s in enumerate(optimizer_state(opt)):
                s.set_data(ms.Tensor(z[f"o__{idx}"]))
        print("STAGE2_RESUMED", start_step, flush=True)
    else:
        zero_scores = evaluate_split(model, val_pairs["val12"])
        zero_mean = mean_metrics(zero_scores)
        log["val12_zero"] = {"rows": zero_scores, "mean": zero_mean}
        log["best_val12_step"] = 0
        log["best_val12_mean"] = zero_mean
        save_arrays(best_ema_path, **init_state)
        print("STAGE2_VAL12_ZERO", zero_mean, flush=True)

    reset_peak_memory(args.device)
    tick = perf_counter()
    for step in range(start_step, args.steps):
        loss_val, current_lr = run_step(model, loss_fn, grad_fn, opt, params, ema_state, train_pairs, mask, args, step)
        log["losses"].append(loss_val)
        log["lrs"].append(current_lr)

        completed = step + 1
        should_eval = (args.eval_every > 0 and completed % args.eval_every == 0) or completed == args.steps
        if should_eval:
            raw_backup = snapshot_params(model)
            apply_params(model, ema_state)
            eval_rows = evaluate_split(model, val_pairs["val12"])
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
            # Prefer higher PSNR-Y provided SSIM-Y does not degrade relative to zero; fallback to strict PSNR-Y improvement if best_step == 0.
            better_psnr = eval_mean[0] > best_mean[0]
            ssim_ok = eval_mean[1] >= zero_mean[1]
            if (better_psnr and ssim_ok) or (log["best_val12_step"] == 0 and better_psnr and best_mean[1] == zero_mean[1] and eval_mean[1] >= zero_mean[1] - 1e-4):
                log["best_val12_step"] = completed
                log["best_val12_mean"] = eval_mean
                save_arrays(best_ema_path, **ema_state)
            print("STAGE2_VAL12", completed, eval_mean, "delta=", [eval_mean[0] - zero_mean[0], eval_mean[1] - zero_mean[1]], flush=True)

        if completed % args.save_every == 0 or completed == args.steps:
            sync_device(args.device)
            log["train_seconds"] += perf_counter() - tick
            log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], peak_memory_bytes(args.device))
            state_arrays = {f"p__{k}": v for k, v in snapshot_params(model).items()}
            state_arrays.update({f"e__{k}": v for k, v in ema_state.items()})
            for idx, s in enumerate(optimizer_state(opt)):
                state_arrays[f"o__{idx}"] = s.asnumpy()
            save_arrays(resume_path, step=np.array([completed], dtype=np.int64), log=json.dumps(log), **state_arrays)
            print("STAGE2_TRAIN", completed, f"{loss_val:.6f}", f"{current_lr:.3e}", f"{log['train_seconds']:.1f}s", flush=True)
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
    print("STAGE2_TRAIN_COMPLETE", digest(training_json), flush=True)
    return log


def bootstrap_summary(cand_rows: dict, zero_rows: dict, ids: list[str], seed: int, min_wins: int) -> dict:
    cand = np.array([cand_rows[k] for k in ids], dtype=np.float64)
    zero = np.array([zero_rows[k] for k in ids], dtype=np.float64)
    diff = cand - zero
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    delta_psnr, delta_ssim = map(float, diff.mean(axis=0))
    wins = int((diff[:, 0] > 0).sum())
    trimmed = float(np.sort(diff[:, 0])[:-1].mean()) if len(diff) > 1 else delta_psnr
    passes = bool(delta_psnr >= 0.02 and wins >= min_wins and delta_ssim >= 0.0 and trimmed >= 0.01)
    return {
        "count": len(ids),
        "zero_mean": [float(zero[:, 0].mean()), float(zero[:, 1].mean())],
        "candidate_mean": [float(cand[:, 0].mean()), float(cand[:, 1].mean())],
        "delta_mean": [delta_psnr, delta_ssim],
        "paired_95_ci": ci,
        "psnr_wins": wins,
        "trimmed_delta_psnr_drop_max": trimmed,
        "passes_gate": passes,
    }


def run_wiseft(args, manifest, provenance, val_pairs):
    train_dir = args.output / "train"
    training_json = train_dir / "training.json"
    if not training_json.is_file():
        raise FileNotFoundError(f"Missing {training_json}; run --mode train first")
    train_log = json.loads(training_json.read_text())
    if train_log.get("provenance") != provenance:
        raise ValueError("training.json provenance mismatch")

    cand_choice = args.candidate
    if cand_choice == "best" and (train_dir / "best-ema.npz").is_file() and train_log.get("best_val12_step", 0) > 0:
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

    model = create_model(args.prior, args.groups)
    w0 = snapshot_params(model)
    with np.load(cand_path, allow_pickle=False) as z:
        w_ema = {k: z[k].copy() for k in w0}
    with np.load(raw_path, allow_pickle=False) as z:
        w_raw = {k: z[k].copy() for k in w0}

    # Evaluate val12 across alphas + raw diagnostic (incrementally cached).
    if "0.0" not in record["val12"] and train_log.get("val12_zero"):
        record["val12"]["0.0"] = train_log["val12_zero"]["rows"]
        save_record(out_path, record)

    arms_val12 = [(str(a), {k: (1.0 - a) * w0[k] + a * w_ema[k] for k in w0}) for a in WISEFT_ALPHAS]
    arms_val12.append(("raw", w_raw))
    for key, state in arms_val12:
        if key in record["val12"]:
            continue
        apply_params(model, state)
        record["val12"][key] = evaluate_split(model, val_pairs["val12"])
        save_record(out_path, record)
        print("WISEFT_VAL12", key, mean_metrics(record["val12"][key]), flush=True)

    # Select alpha on val12 ONLY (prefer smaller alpha on ties, require delta_ssim >= 0).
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

    # Evaluate ONLY 0.0 and selected_alpha on untouched confirm8.
    for key, alpha_val in (("0.0", 0.0), (str(selected_alpha), selected_alpha)):
        if key in record["confirm8"]:
            continue
        state = {k: (1.0 - alpha_val) * w0[k] + alpha_val * w_ema[k] for k in w0}
        apply_params(model, state)
        record["confirm8"][key] = evaluate_split(model, val_pairs["confirm8"])
        save_record(out_path, record)
        print("WISEFT_CONFIRM8", key, mean_metrics(record["confirm8"][key]), flush=True)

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
    print("STAGE2_WISEFT_COMPLETE", digest(out_path), json.dumps(record["selection"], ensure_ascii=False), flush=True)
    return record


def run_export(args, manifest, provenance, val_pairs):
    wise_path = args.output / "wiseft" / "wiseft-result.json"
    train_dir = args.output / "train"
    training_json = train_dir / "training.json"
    train_log = json.loads(training_json.read_text())
    if wise_path.is_file():
        wise = json.loads(wise_path.read_text())
        alpha = args.alpha if args.alpha is not None else float(wise["selection"]["selected_alpha"])
        cand_label = wise["context"]["candidate_label"]
        cand_path = train_dir / ("best-ema.npz" if cand_label.startswith("best-") else "final-ema.npz")
    else:
        alpha = args.alpha if args.alpha is not None else 1.0
        cand_path = train_dir / ("best-ema.npz" if (train_dir / "best-ema.npz").is_file() else "final-ema.npz")
        cand_label = cand_path.stem

    model = create_model(args.prior, args.groups)
    w0 = snapshot_params(model)
    with np.load(cand_path, allow_pickle=False) as z:
        w_ema = {k: z[k].copy() for k in w0}
    blended = {k: (1.0 - alpha) * w0[k] + alpha * w_ema[k] for k in w0}
    apply_params(model, blended)

    export_dir = args.output / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = export_dir / "stage2-folded.ckpt"
    kernel_path = export_dir / "stage2-upsample-interior.npz"
    ms.save_checkpoint(model, str(ckpt_path))
    train_param_count = sum(p.size for p in model.get_parameters())
    if args.groups == 12 and train_param_count != FOLDED_TRAIN_PARAMS_12G:
        raise ValueError(f"Unexpected exported folded checkpoint param count: {train_param_count}")

    first_lr, _ = load_pair(*val_pairs["val12"][manifest["val12_ids"][0]])
    crop_lr = first_lr[:64, :64]
    parity, (weight, bias) = check_refold_parity(model, crop_lr, args.device)
    if args.groups == 12 and parity["deploy_parameters"] != DEPLOY_PARAMS_12G:
        raise ValueError(f"Unexpected refolded deploy param count: {parity['deploy_parameters']}")
    save_arrays(kernel_path, weight=weight, bias=bias)

    summary = {
        "provenance": provenance,
        "alpha": alpha,
        "candidate_label": cand_label,
        "candidate_sha256": digest(cand_path),
        "folded_parameters": train_param_count,
        "deploy_parameters": parity["deploy_parameters"],
        "ckpt_sha256": digest(ckpt_path),
        "kernel_sha256": digest(kernel_path),
        "refold_parity": parity,
        "completed_steps": train_log["completed_steps"],
    }
    summary_path = export_dir / "export-summary.json"
    save_record(summary_path, summary)
    print("STAGE2_EXPORT_COMPLETE", digest(summary_path), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="Prior directory containing teacher-folded.ckpt and kit/")
    parser.add_argument("manifest", type=Path, help="Path to results/drct_stage2_val_manifest.json")
    parser.add_argument("output", type=Path, help="Persistent experiment output directory")
    parser.add_argument("--train-dir", action="append", type=Path, required=True, help="Root containing DIV2K/Flickr2K training dirs")
    parser.add_argument("--val-dir", action="append", type=Path, default=[], help="Optional extra roots for DIV2K valid images")
    parser.add_argument("--device", choices=("CPU", "Ascend"), default="Ascend")
    parser.add_argument("--mode", choices=("inputs", "smoke", "train", "wiseft", "export", "all"), default="all")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--patch", type=int, default=96)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--min-lr", type=float, default=5e-7)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--w-y-mse", type=float, default=1.0)
    parser.add_argument("--w-rgb-mse", type=float, default=0.5)
    parser.add_argument("--w-ssim", type=float, default=0.002)
    parser.add_argument("--w-l1", type=float, default=0.0)
    parser.add_argument("--w-hf-mse", type=float, default=0.0, help="Optional multi-scale high-frequency subband Y-MSE weight")
    parser.add_argument("--hard-patch-k", type=int, default=1, help="Candidate crops per sample for LR texture/edge hard-patch mining")
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--seed", type=int, default=120620)
    parser.add_argument("--candidate", choices=("best", "final"), default="best")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--init-npz", type=Path, default=None, help="Optional .npz state to warm-start training from")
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
        info = {
            "train_pairs_total": len(train_pairs),
            "train_pairs_per_root": per_root_counts,
            "missing_val12": missing["val12"],
            "missing_confirm8": missing["confirm8"],
            "prior_hashes": prior_hashes,
        }
        print(json.dumps(info, indent=2))
        return

    if missing["val12"] or missing["confirm8"]:
        parser.error(f"Missing manifest-verified validation pairs: {missing}")

    configure_device(args.device)
    repo = Path(__file__).resolve().parent
    sources = {
        name: digest(repo / name)
        for name in (
            Path(__file__).name,
            "drct_l.py",
            "drct_polyphase_tail.py",
            "evaluate_set14.py",
            "probe_drct_fold_upsampler.py",
            "probe_drct_fused_attention.py",
        )
    }
    train_pair_fingerprints = [[p[0].name, p[1].name, p[2], p[3]] for p in train_pairs]
    import hashlib

    train_list_sha = hashlib.sha256(json.dumps(train_pair_fingerprints).encode("utf-8")).hexdigest()
    provenance = {
        "device": args.device,
        "mindspore": ms.__version__,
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
        "loss_weights": {
            "w_y_mse": args.w_y_mse,
            "w_rgb_mse": args.w_rgb_mse,
            "w_ssim": args.w_ssim,
            "w_l1": args.w_l1,
        },
        "seed": args.seed,
    }
    if args.init_npz is not None:
        provenance["init_npz_sha256"] = digest(args.init_npz)
    if args.w_hf_mse > 0.0:
        provenance["loss_weights"]["w_hf_mse"] = args.w_hf_mse
    if args.hard_patch_k > 1:
        provenance["hard_patch_k"] = args.hard_patch_k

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
