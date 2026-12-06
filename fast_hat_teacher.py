"""Fast native-Conv2d HAT-L teacher wrapper and resumable offline DF2K crop cache builder."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
from mindspore import nn
import numpy as np

from drct_l import WINDOW
from hat_l_mindspore import OVERLAP, HATLarge, HybridGroup, Weights, prepare_hat_geometry
from pilot_drct_head import save_record
from region_pilot import digest
from train_div2k import load_pair
from train_drct_folded_stage2 import BT601_OFFSET, BT601_WEIGHTS, configure_device, discover_training_pairs, sync_device


def psnr_y_shaved4(pred_rgb_f32: np.ndarray, hr_rgb_u8: np.ndarray) -> float:
    """Compute shaved 4px BT.601 Y-channel PSNR (float domain) between prediction and HR uint8."""
    p = np.clip(pred_rgb_f32[4:-4, 4:-4], 0.0, 1.0)
    h = hr_rgb_u8[4:-4, 4:-4].astype(np.float32) / np.float32(255.0)
    py = BT601_OFFSET + p @ BT601_WEIGHTS
    hy = BT601_OFFSET + h @ BT601_WEIGHTS
    mse = float(np.mean((py - hy) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


class FastWeights(Weights):
    """Use native MindSpore nn.Conv2d instead of chunked matmul unfold for fast Ascend inference."""

    def conv(self, key):
        weight = self.tensor(key + ".weight")
        bias = self.tensor(key + ".bias")
        out_c, in_c, k, _ = weight.shape
        return nn.Conv2d(
            in_c,
            out_c,
            k,
            stride=1,
            pad_mode="pad" if k > 1 else "valid",
            padding=k // 2 if k > 1 else 0,
            has_bias=True,
            weight_init=weight,
            bias_init=bias,
        )


class FastHATLarge(nn.Cell):
    """Exact HAT-L architecture backed by native nn.Conv2d convolutions."""

    def __init__(self, archive):
        super().__init__()
        weights = FastWeights(archive)
        self.sa = weights.indices("relative_position_index_SA", (2 * WINDOW - 1) ** 2)
        self.oca = weights.indices("relative_position_index_OCA", (WINDOW + OVERLAP - 1) ** 2)
        self.mean = ms.Tensor(np.array([0.4488, 0.4371, 0.4040], np.float32).reshape(1, 3, 1, 1))
        self.conv_first = weights.conv("conv_first")
        self.patch_norm = weights.norm("patch_embed.norm")
        self.groups = nn.CellList([HybridGroup(weights, f"layers.{i}") for i in range(12)])
        self.norm = weights.norm("norm")
        self.conv_after_body = weights.conv("conv_after_body")
        self.tail = nn.SequentialCell(
            weights.conv("conv_before_upsample.0"),
            nn.LeakyReLU(alpha=0.01),
            weights.conv("upsample.0"),
            nn.PixelShuffle(2),
            weights.conv("upsample.2"),
            nn.PixelShuffle(2),
            weights.conv("conv_last"),
        )
        if weights.used != set(archive.files):
            raise ValueError("Unexpected keys in HAT-L EMA archive")
        if sum(p.size for p in self.trainable_params()) != 40846575:
            raise ValueError("HAT-L EMA parameter count differs")

    def construct(self, image, mask, overlap):
        shallow = self.conv_first(image - self.mean)
        x = self.patch_norm(shallow.transpose(0, 2, 3, 1))
        for group in self.groups:
            x = group(x, self.sa, self.oca, mask, overlap)
        x = self.conv_after_body(self.norm(x).transpose(0, 3, 1, 2)) + shallow
        return self.tail(x) + self.mean


def predict_hat_crop(model: nn.Cell, rgb_u8: np.ndarray, mask: ms.Tensor, overlap: ms.Tensor) -> np.ndarray:
    """Run HAT-L forward on a window-aligned uint8 LR crop and return HWC float32 prediction."""
    img = np.ascontiguousarray(rgb_u8.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
    out = model(ms.Tensor(img), mask, overlap).asnumpy()[0].transpose(1, 2, 0)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite HAT-L crop prediction")
    return out


def crop_sample(lr_rgb: np.ndarray, hr_rgb: np.ndarray, crop: int, seed: int, idx: int):
    lh, lw = lr_rgb.shape[:2]
    if lh < crop or lw < crop:
        raise ValueError(f"Image too small ({lw}x{lh}) for crop={crop}")
    rng = np.random.default_rng([seed, idx])
    y = int(rng.integers(lh - crop + 1))
    x = int(rng.integers(lw - crop + 1))
    lr_c = np.ascontiguousarray(lr_rgb[y : y + crop, x : x + crop], dtype=np.uint8)
    hr_c = np.ascontiguousarray(hr_rgb[4 * y : 4 * (y + crop), 4 * x : 4 * (x + crop)], dtype=np.uint8)
    return lr_c, hr_c


def save_crop_npz(path: Path, lr: np.ndarray, hr: np.ndarray, hat_f16: np.ndarray):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, lr=lr, hr=hr, hat=hat_f16)
    tmp.replace(path)


def is_valid_crop_npz(path: Path, crop: int) -> tuple[bool, float | None]:
    if not path.is_file():
        return False, None
    try:
        with np.load(path, allow_pickle=False) as z:
            if not {"lr", "hr", "hat"}.issubset(set(z.files)):
                return False, None
            lr = z["lr"]
            hr = z["hr"]
            hat = z["hat"]
            if lr.shape != (crop, crop, 3) or hr.shape != (4 * crop, 4 * crop, 3) or hat.shape != hr.shape:
                return False, None
            psnr = psnr_y_shaved4(hat.astype(np.float32), hr)
            if not np.isfinite(psnr):
                return False, None
            return True, psnr
    except Exception:
        return False, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hat_ema", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--train-dir", action="append", type=Path, required=True)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--max-crops", type=int, default=0)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--skip-calibration", action="store_true")
    args = parser.parse_args()

    if args.crop % WINDOW != 0:
        parser.error(f"--crop must be a multiple of window size {WINDOW}")

    manifest = json.loads(args.manifest.read_text())
    excluded = set(manifest["val12_ids"]) | set(manifest["confirm8_ids"])
    pairs, per_root_counts = discover_training_pairs(args.train_dir, excluded, args.crop)
    if args.max_crops > 0:
        pairs = pairs[: args.max_crops]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_device(args.device)
    hat_ema_sha = digest(args.hat_ema)
    with np.load(args.hat_ema, allow_pickle=False) as archive:
        fast_model = FastHATLarge(archive)
        fast_model.set_train(False)
        mask, overlap = prepare_hat_geometry(args.crop, args.crop)

        calibration = None
        if not args.skip_calibration:
            lr0, hr0 = load_pair(pairs[0][0], pairs[0][1])
            lr_c0, _ = crop_sample(lr0, hr0, args.crop, args.seed, 0)
            sync_device(args.device)
            t0 = perf_counter()
            fast_pred = predict_hat_crop(fast_model, lr_c0, mask, overlap)
            sync_device(args.device)
            fast_s = perf_counter() - t0

            exact_model = HATLarge(archive)
            exact_model.set_train(False)
            sync_device(args.device)
            t1 = perf_counter()
            exact_pred = predict_hat_crop(exact_model, lr_c0, mask, overlap)
            sync_device(args.device)
            exact_s = perf_counter() - t1
            del exact_model

            diff = np.abs(fast_pred - exact_pred)
            max_abs = float(np.max(diff))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            calibration = {"max_abs": max_abs, "rmse": rmse, "fast_s": fast_s, "exact_s": exact_s}
            print(
                f"FAST_HAT_CALIBRATION max_abs={max_abs:.6e} rmse={rmse:.6e} fast_s={fast_s:.3f} exact_s={exact_s:.3f}",
                flush=True,
            )
            if max_abs >= 5e-3 or rmse >= 5e-4:
                raise ValueError(f"FastHATLarge calibration failed: {calibration}")

    psnr_sum = 0.0
    generated = 0
    skipped = 0
    total = len(pairs)
    t_start = perf_counter()
    for idx, (lr_path, hr_path, _, _) in enumerate(pairs):
        out_file = args.output_dir / f"crop_{idx:05d}.npz"
        valid, cached_psnr = is_valid_crop_npz(out_file, args.crop)
        if valid and cached_psnr is not None:
            psnr_sum += cached_psnr
            skipped += 1
        else:
            lr_rgb, hr_rgb = load_pair(lr_path, hr_path)
            lr_c, hr_c = crop_sample(lr_rgb, hr_rgb, args.crop, args.seed, idx)
            hat_f32 = predict_hat_crop(fast_model, lr_c, mask, overlap)
            psnr_sum += psnr_y_shaved4(hat_f32, hr_c)
            hat_f16 = np.ascontiguousarray(np.clip(hat_f32, -0.1, 1.1).astype(np.float16))
            save_crop_npz(out_file, lr_c, hr_c, hat_f16)
            generated += 1
        done = idx + 1
        if done % 250 == 0 or done == total:
            elapsed = perf_counter() - t_start
            print(
                f"FAST_HAT_CACHE {done}/{total} {elapsed:.1f}s mean_psnr_y={psnr_sum / float(done):.4f} "
                f"(generated={generated} skipped={skipped})",
                flush=True,
            )

    sync_device(args.device)
    total_elapsed = perf_counter() - t_start
    mean_psnr_y = psnr_sum / float(max(1, total))
    record = {
        "hat_ema_sha256": hat_ema_sha,
        "manifest_sha256": digest(args.manifest),
        "crop": args.crop,
        "seed": args.seed,
        "count": total,
        "generated": generated,
        "skipped": skipped,
        "per_root_counts": per_root_counts,
        "calibration": calibration,
        "elapsed_seconds": total_elapsed,
        "mean_hat_psnr_y": mean_psnr_y,
    }
    save_record(args.output_dir / "cache_manifest.json", record)
    print(f"FAST_HAT_CACHE_COMPLETE {total} {total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
