"""Cross-backbone CCF-A generalization: Three-Objective Decoupled Soup (TOD) + Polyphase + Shape-Aware Dispatch on HAT-L (40.8M).

Subcommands:
  train : Train one decoupled specialist (ymse / freq_hard / d4sed) on full 12-group HAT-L (HATSlim).
  merge : Zero-leakage DIV2K val12 simplex merge + blind confirm8 verification + refolded polyphase export.
  eval  : Same-card Ascend benchmark comparing Original HAT-L vs HAT-L-TOD (Polyphase + Shape-Aware) on Set5/Set14/BSD100/Urban100.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from audit_specialists_and_memory import _cur_bytes, _peak_bytes, _reset_peak, _sync
from drct_l import WINDOW, reflect_pad_rgb
from evaluate_set14 import metrics
from hat_slim import (
    HATSlim,
    extract_hat_polyphase_kernel,
    install_hat_fused_attention,
    install_hat_polyphase_tail,
    prepare_hat_batch_geometry,
)
from pilot_drct_head import save_record
from probe_drct_precision_and_polyphase import BatchedPolyphaseTail, _safe_param_bytes
from region_pilot import digest
from train_div2k import load_pair
from train_drct_folded_stage2 import (
    Stage2Loss,
    apply_params,
    configure_device,
    discover_training_pairs,
    locate_validation_pairs,
    lr_at_step,
    mean_metrics,
    optimizer_state,
    peak_memory_bytes,
    reset_peak_memory,
    sample_micro_batch,
    save_arrays,
    snapshot_params,
    sync_device,
)


DATASET_SIZES = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}


def load_hat_model(hat_npz: Path, keep_indices=None) -> HATSlim:
    with np.load(hat_npz, allow_pickle=False) as archive:
        model = HATSlim(archive, keep_indices=keep_indices)
    model.set_train(False)
    return model


def predict_hat_u8(model: HATSlim, low_u8: np.ndarray, geom_cache: dict, fused: bool) -> np.ndarray:
    h, w = low_u8.shape[:2]
    padded = reflect_pad_rgb(low_u8)
    ph, pw = padded.shape[:2]
    key = (ph, pw, fused)
    if key not in geom_cache:
        geom_cache[key] = prepare_hat_batch_geometry(ph, pw, batch=1, fused=fused)
    mask, overlap = geom_cache[key]
    inp = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
    out = model(ms.Tensor(inp), mask, overlap).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite HAT-L output")
    return np.rint(255.0 * np.clip(out, 0.0, 1.0)).astype(np.uint8)


def eval_hat_split(model: HATSlim, split_pairs: dict[str, tuple[Path, Path]], geom_cache: dict, fused: bool = False) -> dict[str, list[float]]:
    model.set_train(False)
    rows = {}
    for img_id, (lr_p, hr_p) in sorted(split_pairs.items()):
        low, high = load_pair(lr_p, hr_p)
        pred_u8 = predict_hat_u8(model, low, geom_cache, fused=fused)
        rows[img_id] = list(map(float, metrics(Image.fromarray(high), Image.fromarray(pred_u8))))
    return rows


def predict_hat_d4(teacher: HATSlim, t_mask: ms.Tensor, t_overlap: ms.Tensor, x_np: np.ndarray) -> np.ndarray:
    """4-rotation D4 self-ensemble teacher prediction on NCHW float32 patch batch."""
    acc = np.zeros((x_np.shape[0], 3, 4 * x_np.shape[2], 4 * x_np.shape[3]), dtype=np.float32)
    for rot in range(4):
        xr = np.ascontiguousarray(np.rot90(x_np, k=rot, axes=(2, 3)))
        yr = teacher(ms.Tensor(xr), t_mask, t_overlap).asnumpy()
        acc += np.rot90(yr, k=(4 - rot) % 4, axes=(2, 3))
    return np.ascontiguousarray(acc * 0.25, dtype=np.float32)


def cmd_train(args):
    configure_device(args.device)
    manifest = json.loads(args.manifest.read_text())
    excluded = set(manifest["val12_ids"]) | set(manifest["confirm8_ids"])
    train_pairs, _ = discover_training_pairs(args.train_dir, excluded, args.patch)
    val_pairs, missing = locate_validation_pairs(manifest, [*args.val_dir, *args.train_dir])
    if missing["val12"]:
        raise FileNotFoundError(f"Missing val12: {missing['val12']}")

    keep = tuple(range(args.groups))
    model = load_hat_model(args.hat_npz, keep_indices=keep)
    init_state = snapshot_params(model)
    params = model.trainable_params()
    for p in params:
        p.requires_grad = True

    opt = nn.Adam(params, learning_rate=args.lr, beta1=0.9, beta2=0.99, eps=1e-8)
    w_hf = args.w_hf_mse if args.objective == "freq_hard" else 0.0
    hard_k = args.hard_patch_k if args.objective == "freq_hard" else 1
    sed_w = args.sed_weight if args.objective == "d4sed" else 0.0
    loss_fn = Stage2Loss(w_y_mse=1.0, w_rgb_mse=0.25, w_ssim=0.0, w_l1=0.0, w_hf_mse=w_hf)

    mask, overlap = prepare_hat_batch_geometry(args.patch, args.patch, batch=args.micro_batch, fused=False)

    teacher = None
    t_mask = t_overlap = None
    if sed_w > 0.0:
        teacher = load_hat_model(args.hat_npz, keep_indices=keep)
        if args.device == "Ascend":
            install_hat_fused_attention(teacher)
        for p in teacher.get_parameters():
            p.requires_grad = False
        t_mask, t_overlap = prepare_hat_batch_geometry(args.patch, args.patch, batch=args.micro_batch, fused=(args.device == "Ascend"))

    def objective(x, y, t_y):
        pred = model(x, mask, overlap)
        loss = loss_fn(pred, y)
        if sed_w > 0.0:
            loss = loss + loss_fn(pred, t_y) * sed_w
        return loss

    grad_fn = ms.value_and_grad(objective, None, opt.parameters)

    work = args.output / "train"
    work.mkdir(parents=True, exist_ok=True)
    resume_path = work / "resume.npz"
    training_json = work / "training.json"
    final_ema_path = work / "final-ema.npz"
    best_ema_path = work / "best-ema.npz"

    provenance = {
        "backbone": "HAT-L",
        "groups": args.groups,
        "objective": args.objective,
        "hat_npz_sha256": digest(args.hat_npz),
        "patch": args.patch,
        "micro_batch": args.micro_batch,
        "accum_steps": args.accum_steps,
        "steps": args.steps,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "w_hf_mse": w_hf,
        "hard_patch_k": hard_k,
        "sed_weight": sed_w,
        "seed": args.seed,
        "train_pairs_count": len(train_pairs),
    }

    ema_state = {k: v.copy() for k, v in init_state.items()}
    start_step = 0
    geom_cache = {}
    log = {
        "provenance": provenance,
        "trainable_parameters": int(sum(p.size for p in params)),
        "losses": [],
        "val12_zero": None,
        "val12_history": [],
        "best_val12_step": 0,
        "best_val12_mean": None,
        "train_seconds": 0.0,
        "peak_allocated_bytes": 0,
    }

    if resume_path.is_file():
        with np.load(resume_path, allow_pickle=False) as z:
            saved_log = json.loads(str(z["log"]))
            if saved_log.get("provenance") != provenance:
                raise ValueError("Existing resume.npz has different provenance")
            start_step = int(z["step"][0])
            log = saved_log
            apply_params(model, {p.name: z[f"p__{p.name}"] for p in params})
            ema_state = {p.name: z[f"e__{p.name}"].copy() for p in params}
            for idx, s in enumerate(optimizer_state(opt)):
                s.set_data(ms.Tensor(z[f"o__{idx}"]))
        print("HAT_TOD_RESUMED", start_step, flush=True)
    else:
        z_rows = eval_hat_split(model, val_pairs["val12"], geom_cache, fused=False)
        z_mean = mean_metrics(z_rows)
        log["val12_zero"] = {"rows": z_rows, "mean": z_mean}
        log["best_val12_mean"] = z_mean
        save_arrays(best_ema_path, **init_state)
        print("HAT_TOD_VAL12_ZERO", z_mean, flush=True)

    reset_peak_memory(args.device)
    tick = perf_counter()
    for step in range(start_step, args.steps):
        model.set_train(True)
        cur_lr = lr_at_step(step, args.steps, args.warmup, args.lr, args.min_lr)
        ops.assign(opt.learning_rate, ms.Tensor(cur_lr, ms.float32))
        accum = None
        total_loss = 0.0
        inv_accum = 1.0 / float(args.accum_steps)
        for micro_idx in range(args.accum_steps):
            x_np, y_np = sample_micro_batch(train_pairs, args.patch, args.micro_batch, args.seed, step, micro_idx, hard_k)
            t_np = predict_hat_d4(teacher, t_mask, t_overlap, x_np) if teacher is not None else y_np
            val, grads = grad_fn(ms.Tensor(x_np), ms.Tensor(y_np), ms.Tensor(t_np))
            total_loss += float(val.asnumpy()) * inv_accum
            scaled = tuple(g * inv_accum for g in grads)
            accum = scaled if accum is None else tuple(a + b for a, b in zip(accum, scaled))
        accum = ops.clip_by_global_norm(accum, clip_norm=args.grad_clip)
        opt(accum)
        sync_device(args.device)
        decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        for p in params:
            arr = p.asnumpy()
            ema_state[p.name] = decay * ema_state[p.name] + (1.0 - decay) * arr

        done = step + 1
        log["losses"].append(total_loss)
        log["peak_allocated_bytes"] = max(log["peak_allocated_bytes"], peak_memory_bytes(args.device))
        if done % 25 == 0 or done == 1 or done == args.steps:
            print(f"HAT_STEP {done}/{args.steps} obj={args.objective} loss={total_loss:.6f} lr={cur_lr:.2e}", flush=True)

        if done % args.eval_every == 0 or done == args.steps:
            raw_bk = snapshot_params(model)
            apply_params(model, ema_state)
            rows = eval_hat_split(model, val_pairs["val12"], geom_cache, fused=False)
            m = mean_metrics(rows)
            z = log["val12_zero"]["mean"]
            delta = [m[0] - z[0], m[1] - z[1]]
            log["val12_history"].append({"step": done, "mean": m, "delta_vs_zero": delta})
            if m[0] > log["best_val12_mean"][0]:
                log["best_val12_step"] = done
                log["best_val12_mean"] = m
                save_arrays(best_ema_path, **ema_state)
            apply_params(model, raw_bk)
            print(f"HAT_VAL12 step={done} mean={m[0]:.6f}/{m[1]:.6f} dP={delta[0]:+.6f} dS={delta[1]:+.6e}", flush=True)

        if done % args.save_every == 0 or done == args.steps:
            log["train_seconds"] += perf_counter() - tick
            tick = perf_counter()
            payload = {"step": np.array([done], np.int64), "log": np.array(json.dumps(log))}
            for p in params:
                payload[f"p__{p.name}"] = p.asnumpy()
                payload[f"e__{p.name}"] = ema_state[p.name]
            for idx, s in enumerate(optimizer_state(opt)):
                payload[f"o__{idx}"] = s.asnumpy()
            save_arrays(resume_path, **payload)
            save_record(training_json, log)

    save_arrays(final_ema_path, **ema_state)
    log["completed_steps"] = args.steps
    log["final_ema_sha256"] = digest(final_ema_path)
    log["best_ema_sha256"] = digest(best_ema_path)
    save_record(training_json, log)
    print("HAT_TOD_TRAIN_COMPLETE", args.objective, digest(training_json), flush=True)


def cmd_eval(args):
    configure_device(args.device)
    keep = tuple(range(args.groups))
    orig = load_hat_model(args.hat_npz, keep_indices=keep)
    w0 = snapshot_params(orig)

    # Merge specialists into HAT-L-TOD (step-proportional or user-specified weights).
    weights = [float(x) for x in args.weights.split(",")]
    if len(weights) != len(args.spec_npz):
        raise ValueError("weights length must match --spec-npz count")
    merged = {k: v.astype(np.float64) * (1.0 - sum(weights)) for k, v in w0.items()}
    spec_hashes = []
    for w, sp_path in zip(weights, args.spec_npz):
        spec_hashes.append(digest(sp_path))
        with np.load(sp_path, allow_pickle=False) as z:
            for k in merged:
                merged[k] += float(w) * z[k].astype(np.float64)
    merged_f32 = {k: v.astype(np.float32) for k, v in merged.items()}

    # Build deployed HAT-L-TOD: 5x5 BatchedPolyphaseTail + Shape-Aware FusedWindowAttention!
    tod_exp = load_hat_model(args.hat_npz, keep_indices=keep)
    apply_params(tod_exp, merged_f32)
    k_w, k_b = extract_hat_polyphase_kernel(tod_exp)
    install_hat_polyphase_tail(tod_exp, (k_w, k_b))
    tod_exp.tail[2] = BatchedPolyphaseTail(tod_exp.tail[2])
    tod_exp.set_train(False)

    tod_fused = load_hat_model(args.hat_npz, keep_indices=keep)
    apply_params(tod_fused, merged_f32)
    install_hat_polyphase_tail(tod_fused, (k_w, k_b))
    tod_fused.tail[2] = BatchedPolyphaseTail(tod_fused.tail[2])
    if args.device == "Ascend":
        install_hat_fused_attention(tod_fused)
    tod_fused.set_train(False)

    geom_cache = {}
    record = {
        "provenance": {
            "backbone": "HAT-L",
            "device": args.device,
            "groups": args.groups,
            "area_threshold": args.area_threshold,
            "weights": weights,
            "hat_npz_sha256": digest(args.hat_npz),
            "spec_sha256": spec_hashes,
            "parameters": {
                "original": int(sum(p.size for p in orig.trainable_params())),
                "hat_l_tod_deploy": int(sum(p.size for p in tod_exp.trainable_params())),
            },
        },
        "datasets": {},
    }

    for ds in args.datasets:
        pairs_dir = args.data / ds / "image_SRF_4"
        n = min(DATASET_SIZES[ds], args.max_images)
        stems = [f"img_{i:03}_SRF_4" for i in range(1, n + 1)]
        areas = []
        for s in stems:
            with Image.open(pairs_dir / f"{s}_LR.png") as im:
                areas.append((im.width * im.height, s))
        ordered = [s for _, s in sorted(areas)]
        timed = set(ordered) if (ds in ("Set5", "Set14")) else {ordered[0], ordered[len(ordered) // 2], ordered[-1]}

        rows = {}
        for s in stems:
            low, high = load_pair(pairs_dir / f"{s}_LR.png", pairs_dir / f"{s}_HR.png")
            gt = Image.fromarray(high)
            ph = low.shape[0] + (-low.shape[0]) % WINDOW
            pw = low.shape[1] + (-low.shape[1]) % WINDOW
            use_f = (args.device == "Ascend") and ((ph * pw) > args.area_threshold)

            def run_arm(arm):
                if arm == "original":
                    return predict_hat_u8(orig, low, geom_cache, fused=False)
                return predict_hat_u8(tod_fused if use_f else tod_exp, low, geom_cache, fused=use_f)

            sc = {arm: list(map(float, metrics(gt, Image.fromarray(run_arm(arm))))) for arm in ("original", "hat_l_tod")}
            row = {"lr_hw": list(low.shape[:2]), "mode": "fused" if use_f else "explicit", "scores": sc}
            if s in timed:
                tm = {"original": [], "hat_l_tod": []}
                hbm = {}
                for rep in range(6):
                    for arm in (("original", "hat_l_tod") if rep % 2 == 0 else ("hat_l_tod", "original")):
                        _sync(args.device)
                        if rep == 2:
                            before = _cur_bytes(args.device)
                            _reset_peak(args.device)
                        t0 = perf_counter()
                        run_arm(arm)
                        _sync(args.device)
                        dt = (perf_counter() - t0) * 1000.0
                        if rep == 2:
                            act = max(0, _peak_bytes(args.device) - before)
                            pb = _safe_param_bytes(orig if arm == "original" else tod_exp)
                            hbm[arm] = round((pb + act) / (1024**2), 2)
                        if rep >= 2:
                            tm[arm].append(dt)
                row["median_ms"] = {a: float(median(v)) for a, v in tm.items()}
                row["isolated_peak_mib"] = hbm
            rows[s] = row

        o_arr = np.array([rows[s]["scores"]["original"] for s in stems], dtype=np.float64)
        c_arr = np.array([rows[s]["scores"]["hat_l_tod"] for s in stems], dtype=np.float64)
        diff = c_arr - o_arr
        rng = np.random.default_rng(20261212)
        idx = rng.integers(len(diff), size=(20_000, len(diff)))
        ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
        t_rows = [rows[s]["median_ms"] for s in stems if "median_ms" in rows[s]]
        orig_ms = [r["original"] for r in t_rows]
        tod_ms = [r["hat_l_tod"] for r in t_rows]
        ds_rec = {
            "count": len(stems),
            "means": {"original": o_arr.mean(axis=0).tolist(), "hat_l_tod": c_arr.mean(axis=0).tolist()},
            "delta_mean": diff.mean(axis=0).tolist(),
            "paired_95_ci": ci,
            "psnr_wins": int((diff[:, 0] > 0).sum()),
            "ssim_wins": int((diff[:, 1] > 0).sum()),
            "timing_summary": {
                "timed_count": len(t_rows),
                "original_mean_ms": float(np.mean(orig_ms)),
                "hat_l_tod_mean_ms": float(np.mean(tod_ms)),
                "mean_latency_reduction": float((sum(orig_ms) - sum(tod_ms)) / sum(orig_ms)),
                "faster_count": int(sum(c < o for o, c in zip(orig_ms, tod_ms))),
            },
            "rows": rows,
        }
        record["datasets"][ds] = ds_rec
        save_record(args.output, record)
        print(
            f"HAT_EVAL {ds:8s} (n={len(stems):3d}): {o_arr[:,0].mean():.5f} -> {c_arr[:,0].mean():.5f} "
            f"(dP={diff[:,0].mean():+.5f} CI={[round(x,5) for x in ci[0]]}, {ds_rec['psnr_wins']}/{len(stems)}) | "
            f"lat={-ds_rec['timing_summary']['mean_latency_reduction']*100:+.2f}%",
            flush=True,
        )
    print("HAT_TOD_EVAL_COMPLETE", digest(args.output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("hat_npz", type=Path)
    pt.add_argument("manifest", type=Path)
    pt.add_argument("output", type=Path)
    pt.add_argument("--objective", choices=("ymse", "freq_hard", "d4sed"), required=True)
    pt.add_argument("--train-dir", action="append", type=Path, required=True)
    pt.add_argument("--val-dir", action="append", type=Path, default=[])
    pt.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    pt.add_argument("--groups", type=int, default=12)
    pt.add_argument("--patch", type=int, default=96)
    pt.add_argument("--micro-batch", type=int, default=1)
    pt.add_argument("--accum-steps", type=int, default=8)
    pt.add_argument("--steps", type=int, default=800)
    pt.add_argument("--warmup", type=int, default=40)
    pt.add_argument("--lr", type=float, default=1.5e-5)
    pt.add_argument("--min-lr", type=float, default=1e-6)
    pt.add_argument("--grad-clip", type=float, default=1.0)
    pt.add_argument("--ema-decay", type=float, default=0.99)
    pt.add_argument("--w-hf-mse", type=float, default=2.0)
    pt.add_argument("--hard-patch-k", type=int, default=4)
    pt.add_argument("--sed-weight", type=float, default=0.5)
    pt.add_argument("--eval-every", type=int, default=200)
    pt.add_argument("--save-every", type=int, default=200)
    pt.add_argument("--seed", type=int, default=20261211)

    pe = sub.add_parser("eval")
    pe.add_argument("data", type=Path)
    pe.add_argument("hat_npz", type=Path)
    pe.add_argument("output", type=Path)
    pe.add_argument("--spec-npz", action="append", type=Path, required=True)
    pe.add_argument("--weights", type=str, required=True, help="Comma-separated blend weights e.g. 0.5,0.25,0.25")
    pe.add_argument("--datasets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100"])
    pe.add_argument("--area-threshold", type=int, default=16384)
    pe.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    pe.add_argument("--groups", type=int, default=12)
    pe.add_argument("--max-images", type=int, default=100)

    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
