"""Benchmark original DRCT-L vs Shape-Aware folded/CW-CAB DRCT-L on Ascend (Set14/BSD100/Urban100)."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from drct_cwcab import DRCTFoldedCWCAB
from drct_l import DRCTLarge, WINDOW, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, infer as fused_infer, prepare_masks
from region_pilot import digest, load_model


DATASET_SIZES = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}
ARMS = ("original", "shape_aware")


def clone_with_fused_attention(explicit_model):
    """Build a sibling model cell sharing parameters while replacing WindowAttention with FusedWindowAttention."""
    if isinstance(explicit_model, DRCTFoldedCWCAB):
        fused = DRCTFoldedCWCAB(groups=len(explicit_model.backbone.layers))
        fused.backbone.upsample = explicit_model.backbone.upsample
        fused.backbone.conv_last = explicit_model.backbone.conv_last
        fused.bridges = explicit_model.bridges
        fused_backbone = fused.backbone
        exp_backbone = explicit_model.backbone
    else:
        fused = DRCTLarge(groups=len(explicit_model.layers), fold_projections=True)
        fused.upsample = explicit_model.upsample
        fused.conv_last = explicit_model.conv_last
        fused_backbone = fused
        exp_backbone = explicit_model

    ms.load_param_into_net(fused_backbone, exp_backbone.parameters_dict(), strict_load=True)
    for layer in fused_backbone.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    fused.set_train(False)
    return fused


def load_candidate(arch: str, ckpt_path: Path, kernel_path: Path):
    if arch == "cwcab":
        model = DRCTFoldedCWCAB(groups=12)
        load_model(model, ckpt_path)
        install_polyphase_tail(model.backbone, kernel_path)
    else:
        model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), ckpt_path), kernel_path)
    model.set_train(False)
    fused_model = clone_with_fused_attention(model)
    return model, fused_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("dataset", help="Dataset name (Set5/Set14/BSD100/Urban100/DIV2K_val80/Manga109)")
    parser.add_argument("output", type=Path)
    parser.add_argument("--arch", choices=("folded", "cwcab"), default="folded")
    parser.add_argument("--ckpt", type=Path, default=None, help="Candidate checkpoint (defaults to prior/teacher-folded.ckpt)")
    parser.add_argument("--kernel", type=Path, default=None, help="Polyphase kernel .npz (defaults to prior/kit/upsample-interior.npz)")
    parser.add_argument("--area-threshold", type=int, default=16384, help="Use explicit attention when padded H*W <= threshold")
    parser.add_argument("--time-all", action="store_true", help="Time every image in the dataset instead of only min/median/max")
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--custom-lr-dir", type=Path, default=None, help="Optional custom LR PNG directory (for DIV2K_val80/Manga109)")
    parser.add_argument("--custom-hr-dir", type=Path, default=None, help="Optional custom HR PNG directory")
    parser.add_argument("--exclude-manifest", type=Path, default=None, help="Exclude val12/confirm8 IDs from DIV2K_val80")
    args = parser.parse_args()

    orig_ckpt = args.prior / "drct-l-ema.ckpt"
    cand_ckpt = args.ckpt if args.ckpt is not None else (args.prior / "teacher-folded.ckpt")
    cand_kernel = args.kernel if args.kernel is not None else (args.prior / "kit/upsample-interior.npz")

    pairs = {}
    if args.custom_lr_dir is not None and args.custom_hr_dir is not None:
        excluded = set()
        if args.exclude_manifest is not None:
            m = json.loads(args.exclude_manifest.read_text())
            excluded = set(m.get("val12_ids", [])) | set(m.get("confirm8_ids", []))
        hr_map = {p.stem: p for p in sorted(args.custom_hr_dir.glob("*.png"))}
        for lr_p in sorted(args.custom_lr_dir.glob("*.png")):
            stem = lr_p.stem
            base_id = stem[:-2] if stem.endswith("x4") else (stem[:-3] if stem.endswith("_LR") else stem)
            if base_id in excluded:
                continue
            hr_p = hr_map.get(base_id) or hr_map.get(f"{base_id}_HR")
            if hr_p is not None:
                pairs[base_id] = [lr_p, hr_p]
        if not pairs:
            raise ValueError(f"No matched LR/HR PNG pairs found under {args.custom_lr_dir} and {args.custom_hr_dir}")
    else:
        if args.dataset not in DATASET_SIZES:
            raise ValueError(f"Unknown standard dataset {args.dataset}; pass --custom-lr-dir and --custom-hr-dir")
        pairs_dir = args.data / args.dataset / "image_SRF_4"
        for number in range(1, DATASET_SIZES[args.dataset] + 1):
            stem = f"img_{number:03}_SRF_4"
            pairs[stem] = [pairs_dir / f"{stem}_{kind}.png" for kind in ("LR", "HR")]

    fingerprint = {
        "dataset": args.dataset,
        "device": args.device,
        "mindspore": ms.__version__,
        "arch": args.arch,
        "area_threshold": args.area_threshold,
        "weights": {
            "original": digest(orig_ckpt),
            "candidate_ckpt": digest(cand_ckpt),
            "candidate_kernel": digest(cand_kernel),
        },
        "source_sha256": digest(Path(__file__)),
        "pairs_sha256": {stem: [digest(p) for p in files] for stem, files in pairs.items()},
        "timing_scope": "in-memory RGB to quantized host RGB, cached mask, batch 1, shape-aware dispatch",
    }
    if args.output.exists():
        record = json.loads(args.output.read_text())
        if fingerprint != record["provenance"]:
            raise ValueError("Existing records were produced with different inputs or code")
    else:
        record = {"provenance": fingerprint, "rows": {}}

    if args.device == "Ascend":
        ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    else:
        ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)

    original = load_model(DRCTLarge(), orig_ckpt)
    explicit_cand, fused_cand = load_candidate(args.arch, cand_ckpt, cand_kernel)
    record["parameters"] = {
        "original": sum(p.size for p in original.trainable_params()),
        "shape_aware": sum(p.size for p in explicit_cand.trainable_params()),
    }

    areas = []
    for stem, (lr, _) in pairs.items():
        with Image.open(lr) as image:
            areas.append((image.width * image.height, stem))
    ordered = [stem for _, stem in sorted(areas)]
    timed = set(ordered) if args.time_all else {ordered[index] for index in (0, len(ordered) // 2, len(ordered) - 1)}

    for stem, (lr, hr) in pairs.items():
        if stem in record["rows"]:
            continue
        with Image.open(lr) as image:
            low = np.asarray(image.convert("RGB"))
        with Image.open(hr) as image:
            high = image.convert("RGB")
        h, w = low.shape[:2]
        if high.size != (4 * w, 4 * h):
            raise ValueError(f"{stem}: LR and HR dimensions do not match")
        padded = tuple(size + (-size) % WINDOW for size in (h, w))
        use_fused = (args.device == "Ascend") and ((padded[0] * padded[1]) > args.area_threshold)
        masks = prepare_masks(padded) if args.device == "Ascend" else (ms.Tensor(shifted_mask(*padded)), None, None)

        def predict(arm):
            if arm == "original":
                return fused_infer(original, low, masks, fused=False)
            if use_fused:
                return fused_infer(fused_cand, low, masks, fused=True)
            return fused_infer(explicit_cand, low, masks, fused=False)

        scores = {arm: list(map(float, metrics(high, Image.fromarray(predict(arm))))) for arm in ARMS}
        row = {"lr_hw": [h, w], "padded_hw": list(padded), "attention_mode": "fused" if use_fused else "explicit", "scores": scores}
        if stem in timed:
            timings = {arm: [] for arm in ARMS}
            for repeat in range(8):
                for arm in (ARMS if repeat % 2 == 0 else ARMS[::-1]):
                    if args.device == "Ascend":
                        ms.runtime.synchronize()
                    begin = perf_counter()
                    predict(arm)
                    if args.device == "Ascend":
                        ms.runtime.synchronize()
                    if repeat >= 2:
                        timings[arm].append((perf_counter() - begin) * 1000.0)
            row["times_ms"] = timings
            row["median_ms"] = {arm: median(values) for arm, values in timings.items()}
        record["rows"][stem] = row
        save_record(args.output, record)
        print(stem, row["attention_mode"], scores, flush=True)

    orig_scores = np.array([record["rows"][s]["scores"]["original"] for s in pairs])
    cand_scores = np.array([record["rows"][s]["scores"]["shape_aware"] for s in pairs])
    diff = cand_scores - orig_scores
    rng = np.random.default_rng(20261206)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    record["means"] = {"original": orig_scores.mean(axis=0).tolist(), "shape_aware": cand_scores.mean(axis=0).tolist()}
    record["delta_mean"] = diff.mean(axis=0).tolist()
    record["paired_95_ci"] = ci
    record["psnr_win_tie_loss"] = [
        int((diff[:, 0] > 0).sum()),
        int((diff[:, 0] == 0).sum()),
        int((diff[:, 0] < 0).sum()),
    ]
    record["ssim_win_tie_loss"] = [
        int((diff[:, 1] > 0).sum()),
        int((diff[:, 1] == 0).sum()),
        int((diff[:, 1] < 0).sum()),
    ]
    timed_rows = [record["rows"][s]["median_ms"] for s in ordered if "median_ms" in record["rows"][s]]
    if timed_rows:
        orig_ms = [r["original"] for r in timed_rows]
        cand_ms = [r["shape_aware"] for r in timed_rows]
        speedups = [(o - c) / o for o, c in zip(orig_ms, cand_ms)]
        record["timing_summary"] = {
            "timed_count": len(timed_rows),
            "original_mean_ms": float(np.mean(orig_ms)),
            "shape_aware_mean_ms": float(np.mean(cand_ms)),
            "mean_latency_reduction": float((sum(orig_ms) - sum(cand_ms)) / sum(orig_ms)),
            "per_image_reduction_min_max": [float(min(speedups)), float(max(speedups))],
            "faster_count": int(sum(c < o for o, c in zip(orig_ms, cand_ms))),
        }
    save_record(args.output, record)
    print("SHAPE_AWARE_BENCHMARK_COMPLETE", args.dataset, digest(args.output), flush=True)


if __name__ == "__main__":
    main()
