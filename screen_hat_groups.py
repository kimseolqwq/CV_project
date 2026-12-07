"""Sensitivity-guided depth pruning screen for HAT-L (12G -> keep_k G) on val12."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from evaluate_set14 import metrics
from hat_slim import (
    HATSlim,
    extract_hat_polyphase_kernel,
    install_hat_polyphase_tail,
    predict_hat_whole,
    prepare_hat_batch_geometry,
    profile_hat_slim,
)
from pilot_drct_head import save_record
from region_pilot import digest
from train_div2k import load_pair
from train_drct_folded_stage2 import configure_device, locate_validation_pairs, mean_metrics, sync_device


def evaluate_val12(model: HATSlim, val12_pairs: dict[str, tuple[Path, Path]]) -> dict[str, list[float]]:
    model.set_train(False)
    scores = {}
    for img_id, (lr_path, hr_path) in val12_pairs.items():
        low, high = load_pair(lr_path, hr_path)
        sr_float = predict_hat_whole(model, low, fused=False)
        sr_u8 = np.rint(np.clip(sr_float, 0.0, 1.0) * 255.0).astype(np.uint8)
        psnr, ssim = metrics(Image.fromarray(high), Image.fromarray(sr_u8))
        scores[img_id] = [float(psnr), float(ssim)]
    return scores


def uniform_subset(total: int, keep_k: int) -> list[int]:
    if keep_k == 7 and total == 12:
        return [0, 2, 4, 6, 8, 10, 11]
    return sorted({int(round(i * (total - 1) / max(1, keep_k - 1))) for i in range(keep_k)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hat_ema", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--val-dir", action="append", type=Path, required=True)
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--keep-k", type=int, default=7)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    val_pairs, missing = locate_validation_pairs(manifest, args.val_dir)
    if missing["val12"]:
        parser.error(f"Missing val12 pairs: {missing['val12']}")
    val12 = val_pairs["val12"]

    configure_device(args.device)
    t0 = perf_counter()
    with np.load(args.hat_ema, allow_pickle=False) as archive:
        full_model = HATSlim(archive, keep_indices=range(12))
        full_scores = evaluate_val12(full_model, val12)
        full_mean = mean_metrics(full_scores)
        full_prof = profile_hat_slim(full_model, side=64)
        print("HAT_SCREEN_FULL_12G", full_mean, flush=True)
        del full_model

        leave_one_out = {}
        for g in range(12):
            kept = [i for i in range(12) if i != g]
            m_g = HATSlim(archive, keep_indices=kept)
            sc = evaluate_val12(m_g, val12)
            mn = mean_metrics(sc)
            drop_psnr = float(full_mean[0] - mn[0])
            drop_ssim = float(full_mean[1] - mn[1])
            leave_one_out[str(g)] = {
                "dropped_group": g,
                "mean": mn,
                "drop_psnr_db": drop_psnr,
                "drop_ssim": drop_ssim,
            }
            print(f"HAT_SCREEN_DROP_{g}", mn, f"drop_psnr={drop_psnr:+.5f}", f"drop_ssim={drop_ssim:+.6f}", flush=True)
            del m_g

        ranked = sorted(range(12), key=lambda g: leave_one_out[str(g)]["drop_psnr_db"], reverse=True)
        sens_top = sorted(ranked[: args.keep_k])
        unif = uniform_subset(12, args.keep_k)
        inner_ranked = [g for g in ranked if g not in (0, 11)]
        ends_sens = sorted([0, 11, *inner_ranked[: max(0, args.keep_k - 2)]])

        raw_candidates = {
            f"sensitivity_top{args.keep_k}": sens_top,
            f"uniform_{args.keep_k}": unif,
            f"ends_plus_sens_{args.keep_k}": ends_sens,
        }

        eval_cache = {}
        candidates = {}
        for label, indices in raw_candidates.items():
            key_t = tuple(indices)
            if key_t not in eval_cache:
                cand = HATSlim(archive, keep_indices=indices)
                scores = evaluate_val12(cand, val12)
                mn = mean_metrics(scores)
                base_prof = profile_hat_slim(cand, side=64)

                # Verify polyphase refold parity on first val12 crop
                first_lr, _ = load_pair(*val12[manifest["val12_ids"][0]])
                crop = first_lr[:64, :64]
                padded = np.pad(crop, ((0, (-crop.shape[0]) % 16), (0, (-crop.shape[1]) % 16), (0, 0)), mode="reflect")
                mask_t, ov_t = prepare_hat_batch_geometry(*padded.shape[:2], batch=1, fused=False)
                x_t = ms.Tensor(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0))
                lin_y = cand(x_t, mask_t, ov_t).asnumpy()
                w_poly, b_poly = extract_hat_polyphase_kernel(cand)
                install_hat_polyphase_tail(cand, (w_poly, b_poly))
                poly_prof = profile_hat_slim(cand, side=64)
                poly_y = cand(x_t, mask_t, ov_t).asnumpy()
                float_err = float(np.max(np.abs(lin_y - poly_y)))
                u8_err = int(
                    np.max(
                        np.abs(
                            np.rint(np.clip(lin_y, 0.0, 1.0) * 255.0).astype(np.int16)
                            - np.rint(np.clip(poly_y, 0.0, 1.0) * 255.0).astype(np.int16)
                        )
                    )
                )
                tol = 5e-4 if args.device == "Ascend" else 2e-4
                if float_err > tol or u8_err > 1:
                    raise ValueError(f"HAT polyphase parity failed for {label}: float={float_err}, u8={u8_err}")

                eval_cache[key_t] = {
                    "keep_indices": list(indices),
                    "val12_mean": mn,
                    "val12_rows": scores,
                    "delta_vs_12g": [float(mn[0] - full_mean[0]), float(mn[1] - full_mean[1])],
                    "base_profile": base_prof,
                    "polyphase_profile": poly_prof,
                    "polyphase_parity": {"max_float_abs": float_err, "max_uint8_diff": u8_err},
                }
                print(
                    f"HAT_SCREEN_CAND {label}",
                    indices,
                    mn,
                    f"params={poly_prof['parameters']}",
                    f"gmac={poly_prof['total_gmac']:.2f}",
                    flush=True,
                )
                del cand
            candidates[label] = eval_cache[key_t]

    sync_device(args.device)
    best_label = max(candidates, key=lambda name: candidates[name]["val12_mean"][0])
    record = {
        "device": args.device,
        "mindspore": ms.__version__,
        "hat_ema_sha256": digest(args.hat_ema),
        "keep_k": args.keep_k,
        "full_12g": {"val12_mean": full_mean, "val12_rows": full_scores, "profile_64": full_prof},
        "leave_one_out": leave_one_out,
        "sensitivity_ranking_desc": ranked,
        "candidates": candidates,
        "selected_label": best_label,
        "selected_indices": candidates[best_label]["keep_indices"],
        "elapsed_seconds": perf_counter() - t0,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    save_record(args.output_json, record)
    print(
        "HAT_SCREEN_COMPLETE",
        best_label,
        candidates[best_label]["keep_indices"],
        candidates[best_label]["val12_mean"],
        digest(args.output_json),
        flush=True,
    )


if __name__ == "__main__":
    main()
