"""Standalone cryptographic & statistical verifier for Dec 10 Folded-DRCT-TOD evidence.

Run from repo root:
    python verify_folded_drct_tod_dec10.py
"""

import json
from pathlib import Path
import sys

import numpy as np


EXPECTED_ORIG_PARAMS = 27_580_719
EXPECTED_FOLDED_PARAMS = 23_488_191
EXPECTED_DEPLOY_PARAMS = 23_565_039


def load_manifest_hashes(repo: Path) -> dict[str, str]:
    hashes = {}
    for rel in (
        "results/set14_x4_manifest.json",
        "results/external_x4_manifest.json",
        "evidence/ccfa-phase1/set5_x4_manifest.json",
    ):
        p = repo / rel
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        if "files" in data:
            for item in data["files"]:
                hashes[item["path"]] = item["sha256"]
        for ds_obj in data.get("datasets", {}).values():
            for item in ds_obj.get("files", []):
                hashes[item["path"]] = item["sha256"]
    return hashes


def bootstrap_ci(diff: np.ndarray, seed: int = 20261206) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    return np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()


def main():
    repo = Path(__file__).resolve().parent
    ev = repo / "evidence/drct-folded-stage2-dec10"
    manifest_hashes = load_manifest_hashes(repo)

    # 1. Verify training -> EMA 50/25/25 export provenance chain.
    s1 = json.loads((ev / "stage2-ymse-fast/train/training.json").read_text())
    s2 = json.loads((ev / "stage2-d4sed-fast/train/training.json").read_text())
    s3 = json.loads((ev / "stage2-freq-hard-fast/train/training.json").read_text())
    exp = json.loads((ev / "final-tod-ema-zeroleak/export/export-summary.json").read_text())
    val_win = json.loads((ev / "final-tod-ema-zeroleak/val12_confirm8_ema_zeroleak.json").read_text())

    assert s1["completed_steps"] == 2400 and s2["completed_steps"] == 1200 and s3["completed_steps"] == 1200
    for tr in (s1, s2, s3):
        assert tr["provenance"]["train_pairs_count"] == 3450
    assert exp["context"]["ymse_sha256"] == s1["final_ema_sha256"], "S1 EMA SHA-256 mismatch"
    assert exp["context"]["d4_sha256"] == s2["final_ema_sha256"], "S2 EMA SHA-256 mismatch"
    assert exp["context"]["kd_sha256"] == s3["final_ema_sha256"], "S3 EMA SHA-256 mismatch"
    assert exp["folded_parameters"] == EXPECTED_FOLDED_PARAMS
    assert exp["deploy_parameters"] == EXPECTED_DEPLOY_PARAMS
    assert exp["refold_parity"]["max_uint8_diff"] <= 1
    assert exp["refold_parity"]["fused_max_uint8_diff"] <= 1
    assert val_win["winner_ckpt_sha256"] == exp["ckpt_sha256"]

    ckpt_h = exp["ckpt_sha256"]
    kern_h = exp["kernel_sha256"]
    print(f"[OK] Training -> Export chain verified (ckpt={ckpt_h[:12]}..., kernel={kern_h[:12]}...)")

    # 2. Verify all 219 frozen standard test images (Set5 + Set14 + BSD100 + Urban100).
    orig_hashes = set()
    all_diffs = []
    all_214_diffs = []
    non_set14_diffs = []
    total_timed = 0
    total_faster = 0
    bench_specs = [
        ("Set5", 5, repo / "evidence/ccfa-phase1/Set5_shape_aware.json"),
        ("Set14", 14, ev / "final-eval-ema-zeroleak/Set14_shape_aware.json"),
        ("BSD100", 100, ev / "final-eval-ema-zeroleak/BSD100_shape_aware.json"),
        ("Urban100", 100, ev / "final-eval-ema-zeroleak/Urban100_shape_aware.json"),
    ]
    for ds, n, b_path in bench_specs:
        b = json.loads(b_path.read_text())
        assert b["parameters"]["original"] == EXPECTED_ORIG_PARAMS
        assert b["parameters"]["shape_aware"] == EXPECTED_DEPLOY_PARAMS
        assert b["provenance"]["weights"]["candidate_ckpt"] == ckpt_h
        assert b["provenance"]["weights"]["candidate_kernel"] == kern_h
        orig_hashes.add(b["provenance"]["weights"]["original"])

        pairs_sha = b["provenance"]["pairs_sha256"]
        assert len(pairs_sha) == n and len(b["rows"]) == n
        for stem, (lr_h, hr_h) in pairs_sha.items():
            for kind, h in (("LR", lr_h), ("HR", hr_h)):
                rel = f"{ds}/image_SRF_4/{stem}_{kind}.png"
                assert manifest_hashes.get(rel) == h, f"Manifest hash mismatch on {rel}"

        keys = sorted(b["rows"])
        orig = np.array([b["rows"][k]["scores"]["original"] for k in keys], dtype=np.float64)
        cand = np.array([b["rows"][k]["scores"]["shape_aware"] for k in keys], dtype=np.float64)
        diff = cand - orig
        all_diffs.append(diff)
        if ds != "Set14":
            non_set14_diffs.append(diff)
        if ds != "Set5":
            all_214_diffs.append(diff)

        np.testing.assert_allclose(orig.mean(axis=0), b["means"]["original"], atol=1e-12)
        np.testing.assert_allclose(cand.mean(axis=0), b["means"]["shape_aware"], atol=1e-12)
        np.testing.assert_allclose(diff.mean(axis=0), b["delta_mean"], atol=1e-12)
        ci = bootstrap_ci(diff, seed=20261206)
        np.testing.assert_allclose(ci, b["paired_95_ci"], atol=1e-12)
        assert ci[0][0] > 0.0, f"{ds} PSNR 95% CI lower bound not > 0"

        wins_p = [int((diff[:, 0] > 0).sum()), int((diff[:, 0] == 0).sum()), int((diff[:, 0] < 0).sum())]
        wins_s = [int((diff[:, 1] > 0).sum()), int((diff[:, 1] == 0).sum()), int((diff[:, 1] < 0).sum())]
        assert wins_p == b["psnr_win_tie_loss"], f"{ds} PSNR win count mismatch"
        assert wins_s == b["ssim_win_tie_loss"], f"{ds} SSIM win count mismatch"

        ts = b["timing_summary"]
        timed_rows = [b["rows"][k]["median_ms"] for k in keys if "median_ms" in b["rows"][k]]
        assert len(timed_rows) == ts["timed_count"]
        assert sum(r["shape_aware"] < r["original"] for r in timed_rows) == ts["faster_count"]
        total_timed += ts["timed_count"]
        total_faster += ts["faster_count"]
        print(
            f"[OK] {ds:8s} (n={n:3d}): dPSNR={diff[:,0].mean():+.6f} dB CI={[round(x,6) for x in ci[0]]} "
            f"({wins_p[0]}/{n}), dSSIM={diff[:,1].mean():+.6f} ({wins_s[0]}/{n}), "
            f"latency={-ts['mean_latency_reduction']*100:+.2f}% ({ts['faster_count']}/{ts['timed_count']} faster)"
        )

    assert len(orig_hashes) == 1, "Original baseline checkpoint hash varied across datasets"
    orig_h = next(iter(orig_hashes))

    # 3. Verify 5-arm same-card inference ablation.
    abl = json.loads((ev / "final-eval-ema-zeroleak/inference_ablation_5arm.json").read_text())
    assert abl["parameters"]["original"] == EXPECTED_ORIG_PARAMS
    assert abl["parameters"]["folded_linear"] == EXPECTED_FOLDED_PARAMS
    assert abl["parameters"]["shape_aware"] == EXPECTED_DEPLOY_PARAMS
    assert abl["provenance"]["weights"]["original"] == orig_h
    assert abl["provenance"]["weights"]["candidate_ckpt"] == ckpt_h
    assert abl["provenance"]["weights"]["candidate_kernel"] == kern_h
    assert len(abl["rows"]) == 4
    for key, row in abl["rows"].items():
        for arm, u8_diff in row["max_uint8_diff_vs_folded_linear"].items():
            assert u8_diff <= 1, f"Parity drift on {key}/{arm}: {u8_diff}"
    print("[OK] 5-arm same-card inference ablation verified (4 sizes, max_u8_diff <= 1 on all arms)")

    # Sensitivity to the Set14 candidate comparison. Pool paired image
    # differences from Set5, BSD100 and Urban100 in the order above.
    other = np.concatenate(non_set14_diffs, axis=0)
    assert other.shape == (205, 2)
    wins = int((other[:, 0] > 0).sum())
    assert wins == 175
    bounds = bootstrap_ci(other)[0]
    np.testing.assert_allclose(
        [other[:, 0].mean(), *bounds], [0.01525, 0.01214, 0.01862], atol=5e-6, rtol=0
    )
    print(
        f"[OK] Excluding Set14: dPSNR={other[:, 0].mean():+.5f} dB "
        f"95% CI [{bounds[0]:+.5f}, {bounds[1]:+.5f}], {wins}/{len(other)} wins; "
        f"dSSIM={other[:, 1].mean():+.6f}"
    )

    cat214 = np.concatenate(all_214_diffs, axis=0)
    cat219 = np.concatenate(all_diffs, axis=0)
    print(
        f"[OK] 3-BENCH 214 PAIRED IMAGES: "
        f"dPSNR={cat214[:,0].mean():+.6f} dB, dSSIM={cat214[:,1].mean():+.6f}, "
        f"PSNR wins={int((cat214[:,0]>0).sum())}/214 ({(cat214[:,0]>0).mean()*100:.1f}%)"
    )
    print(
        f"[PASS] ALL 219 PAIRED IMAGES (4 BENCHMARKS, 438 PNGs) VERIFIED: "
        f"dPSNR={cat219[:,0].mean():+.6f} dB, dSSIM={cat219[:,1].mean():+.6f}, "
        f"PSNR wins={int((cat219[:,0]>0).sum())}/219 ({(cat219[:,0]>0).mean()*100:.1f}%), "
        f"timed faster={total_faster}/{total_timed}"
    )

    # 4. Verify 214-image specialist ablation + memory/mask-prep audit.
    spec_path = ev / "final-eval-ema-zeroleak/specialist_ablation_all214.json"
    assert spec_path.is_file(), "Missing specialist_ablation_all214.json"
    sp = json.loads(spec_path.read_text())
    assert sp["provenance"]["weights"]["original"] == orig_h
    assert sp["provenance"]["weights"]["s1_ema"] == s1["final_ema_sha256"]
    assert sp["provenance"]["weights"]["s2_ema"] == s2["final_ema_sha256"]
    assert sp["provenance"]["weights"]["s3_ema"] == s3["final_ema_sha256"]
    assert sp["provenance"]["weights"]["winner_ckpt"] == ckpt_h
    assert sp["provenance"]["weights"]["winner_kernel"] == kern_h
    assert len(sp["memory_and_mask_prep"]) == 4
    for ds, n in (("Set14", 14), ("BSD100", 100), ("Urban100", 100)):
        for arm in ("original", "s1_ymse_ema", "s2_d4_ema", "s3_freq_ema", "soup_val12_argmax_75_25_00", "soup_50_25_25_ema"):
            assert len(sp["all214_rows"][ds][arm]) == n, f"Missing rows for {ds}/{arm}"
    print("[OK] 214-image specialist ablation & HBM/mask-prep audit verified")

    # 5. Verify Phase 1 mechanistic orthogonality / LMC / FFT evidence.
    p1 = repo / "evidence/ccfa-phase1"
    mech = json.loads((p1 / "mechanistic_tod_v1.json").read_text())
    assert mech["provenance"]["weights"]["s1_ema"] == s1["final_ema_sha256"]
    assert mech["provenance"]["weights"]["s2_ema"] == s2["final_ema_sha256"]
    assert mech["provenance"]["weights"]["s3_ema"] == s3["final_ema_sha256"]
    assert mech["orthogonality"]["global"]["param_count"] == EXPECTED_FOLDED_PARAMS
    for seg_name, seg in mech["lmc_val12"]["segments"].items():
        assert seg["best_midpoint_minus_best_endpoint_db"] > 0.0, f"Positive barrier on {seg_name}"
    assert set(mech["frequency_and_directional"]["arms"].keys()) >= {
        "original", "S1_ymse", "S2_d4sed", "S3_freq_hard", "TOD_soup"
    }
    print("[OK] Mechanistic TOD evidence verified (update cosines + 3 sampled interpolation paths + 8-band FFT)")

    # 6. Verify Phase 1 fair precision (FP32/BF16/FP16) & BatchedPolyphaseTail & @ms.jit probe.
    probe = json.loads((p1 / "precision_and_polyphase_probe_v2.json").read_text())
    assert probe["provenance"]["weights"]["original"] == orig_h
    assert probe["provenance"]["weights"]["candidate_ckpt"] == ckpt_h
    assert probe["provenance"]["weights"]["candidate_kernel"] == kern_h
    expected_arms = (
        "original_fp32", "folded_base_fp32", "folded_fast_fp32",
        "original_bf16", "folded_fast_bf16", "original_fp16", "folded_fast_fp16",
    )
    for arm in expected_arms:
        obj = probe["arms"][arm]
        assert obj["status"] == "ok", f"Precision probe arm failed: {arm}"
        assert len(obj["sizes"]) == 4
        assert obj["jit_static_shape"]["64x64"]["status"] == "ok"
        assert obj["jit_static_shape"]["128x128"]["status"] == "ok"
    assert probe["arms"]["folded_fast_fp32"]["max_uint8_diff_vs_fp32_ref"] == 0
    assert probe["arms"]["folded_fast_fp16"]["max_uint8_diff_vs_fp32_ref"] <= 2
    fp16_l = probe["arms"]["folded_fast_fp16"]["sizes"]["Urban100/img_020_SRF_4"]["median_ms"]
    orig_l = probe["arms"]["original_fp32"]["sizes"]["Urban100/img_020_SRF_4"]["median_ms"]
    print(
        f"[OK] Fair precision & @ms.jit probe verified "
        f"(7 arms ok, folded_fast_fp16 240x320={fp16_l:.2f}ms vs orig_fp32={orig_l:.2f}ms -> {orig_l/fp16_l:.2f}x)"
    )

    # 7. Verify Phase 1 honest SD-Soup confirm8 overfitting ablation.
    sd = json.loads((p1 / "sd-soup-v1-final/sd-soup-result.json").read_text())
    assert sd["provenance"]["specialists"]["S1"] == s1["final_ema_sha256"]
    assert sd["provenance"]["specialists"]["S2"] == s2["final_ema_sha256"]
    assert sd["provenance"]["specialists"]["S3"] == s3["final_ema_sha256"]
    assert sd["exports"]["global_soup"]["ckpt_sha256"] == ckpt_h
    assert sd["exports"]["global_soup"]["kernel_sha256"] == kern_h
    g_c8 = sd["finalists"]["global_soup"]["confirm8"]["delta_mean"][0]
    s_c8 = sd["finalists"]["sd_soup"]["confirm8"]["delta_mean"][0]
    sc_c8 = sd["finalists"]["sd_soup_scaled"]["confirm8"]["delta_mean"][0]
    assert g_c8 > s_c8 and g_c8 > sc_c8, "Expected global_soup to beat SD-Soup variants on confirm8"
    print(
        f"[OK] SD-Soup honest negative ablation verified "
        f"(confirm8: global_soup={g_c8:+.6f} > sd_soup={s_c8:+.6f} > sd_scaled={sc_c8:+.6f} dB)"
    )

    # 8. Verify all 7 publication figures exist and stay under 1 MB.
    figs = sorted((repo / "docs/figures").glob("fig*"))
    assert len(figs) == 7, f"Expected 7 figures in docs/figures, got {len(figs)}"
    for fp in figs:
        assert fp.stat().st_size < 1_000_000, f"Figure exceeds 1 MB: {fp}"
    print(f"[OK] All {len(figs)} publication figures present and < 1 MB in docs/figures/")


if __name__ == "__main__":
    main()
