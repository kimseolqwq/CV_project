"""Score folded DRCT-L weight-space candidates (and blends) on Set14 x4 with PSNR-Y / SSIM-Y.

Each --cand is NAME=PATH:WEIGHT[,PATH:WEIGHT...]; the remaining weight (1 - sum) goes to the
pretrained folded anchor (prior/teacher-folded.ckpt). NAME=w0 with no spec scores the anchor itself.
"""

import argparse
import json
import math
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import predict_drct_float
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest
from train_drct_folded_stage2 import apply_params, configure_device, create_model, snapshot_params

SET14_COUNT = 14


def parse_cand(text: str):
    if "=" not in text:
        return text, []
    name, spec = text.split("=", 1)
    parts = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        path, weight = item.rsplit(":", 1)
        parts.append((Path(path), float(weight)))
    return name, parts


def load_state(path: Path, template: dict) -> dict:
    with np.load(path, allow_pickle=False) as z:
        state = {}
        for k, ref in template.items():
            arr = z[k]
            if arr.shape != ref.shape:
                raise ValueError(f"{path}: shape mismatch for {k}")
            state[k] = arr.astype(np.float64)
    return state


def blend(w0: dict, parts, cache: dict) -> dict:
    total = sum(w for _, w in parts)
    if total > 1.0 + 1e-9 or any(not math.isfinite(w) or w < 0 for _, w in parts):
        raise ValueError(f"Invalid blend weights: {parts}")
    a0 = 1.0 - total
    out = {k: a0 * v.astype(np.float64) for k, v in w0.items()}
    for path, w in parts:
        if path not in cache:
            cache[path] = load_state(path, w0)
        for k in out:
            out[k] += w * cache[path][k]
    return {k: out[k].astype(w0[k].dtype) for k in out}


def score_set14(model, pairs_dir: Path) -> dict:
    model.set_train(False)
    rows = {}
    for index in range(1, SET14_COUNT + 1):
        stem = f"img_{index:03}_SRF_4"
        with Image.open(pairs_dir / f"{stem}_LR.png") as lr_img:
            low = np.asarray(lr_img.convert("RGB"))
        with Image.open(pairs_dir / f"{stem}_HR.png") as hr_img:
            high = hr_img.convert("RGB")
        if high.size != (4 * low.shape[1], 4 * low.shape[0]):
            raise ValueError(f"{stem}: LR/HR size mismatch")
        sr = predict_drct_float(model, low)
        sr_u8 = np.rint(np.clip(sr, 0.0, 1.0) * 255.0).astype(np.uint8)
        psnr, ssim = metrics(high, Image.fromarray(sr_u8))
        rows[stem] = [float(psnr), float(ssim)]
    return rows


def summarize(rows: dict, base: dict, seed: int) -> dict:
    keys = sorted(rows)
    cand = np.array([rows[k] for k in keys])
    zero = np.array([base[k] for k in keys])
    diff = cand - zero
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(20_000, len(diff)))
    ci = np.quantile(diff[idx].mean(axis=1), (0.025, 0.975), axis=0).T.tolist()
    return {
        "mean": cand.mean(axis=0).tolist(),
        "delta_vs_w0": diff.mean(axis=0).tolist(),
        "paired_95_ci": ci,
        "psnr_win_tie_loss": [int((diff[:, 0] > 0).sum()), int((diff[:, 0] == 0).sum()), int((diff[:, 0] < 0).sum())],
        "ssim_win_tie_loss": [int((diff[:, 1] > 0).sum()), int((diff[:, 1] == 0).sum()), int((diff[:, 1] < 0).sum())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="Directory with teacher-folded.ckpt")
    parser.add_argument("pairs", type=Path, help="Set14/image_SRF_4 directory")
    parser.add_argument("output", type=Path, help="Resumable JSON output")
    parser.add_argument("--cand", action="append", default=[], help="NAME=PATH:W[,PATH:W]")
    parser.add_argument("--device", choices=("Ascend", "CPU"), default="Ascend")
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    cands = [("w0", [])] + [parse_cand(c) for c in args.cand]
    if len({name for name, _ in cands}) != len(cands) or any(not name for name, _ in cands):
        parser.error("Candidate names must be nonempty, unique, and not w0")
    if args.groups != 12 and args.output.exists():
        parser.error("Use a fresh output for randomly initialized smoke models")

    source_dir = Path(__file__).resolve().parent
    paths = [
        args.pairs / f"img_{i:03}_SRF_4_{kind}.png"
        for i in range(1, SET14_COUNT + 1) for kind in ("LR", "HR")
    ]
    protocol = {
        "device": args.device,
        "mindspore": ms.__version__,
        "groups": args.groups,
        "anchor_sha256": digest(args.prior / "teacher-folded.ckpt") if args.groups == 12 else None,
        "source_sha256": {
            name: digest(source_dir / name)
            for name in (Path(__file__).name, "drct_l.py", "evaluate_set14.py", "train_drct_folded_stage2.py")
        },
        "pairs_sha256": {p.name: digest(p) for p in paths},
    }
    keys = {f"img_{i:03}_SRF_4" for i in range(1, SET14_COUNT + 1)}
    record = json.loads(args.output.read_text()) if args.output.is_file() else {
        "protocol": protocol, "rows": {}, "specs": {}
    }
    if record.get("protocol") != protocol:
        parser.error("Existing result has different or missing provenance; use a fresh output path")
    configure_device(args.device)
    model = create_model(args.prior, args.groups)
    w0 = snapshot_params(model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    for name, parts in cands:
        spec = [[str(p), w, digest(p)] for p, w in parts]
        if set(record["rows"].get(name, {})) == keys and record["specs"].get(name) == spec:
            continue
        apply_params(model, blend(w0, parts, cache) if parts else w0)
        record["rows"][name] = score_set14(model, args.pairs)
        record["specs"][name] = spec
        save_record(args.output, record)
        mean = np.mean(list(record["rows"][name].values()), axis=0)
        print("SET14_CAND", name, mean.tolist(), flush=True)

    base = record["rows"]["w0"]
    record["summary_seed"] = args.seed
    record["summary"] = {name: summarize(record["rows"][name], base, args.seed) for name, _ in cands}
    ranked = sorted(record["summary"].items(), key=lambda kv: kv[1]["mean"][0], reverse=True)
    record["ranking_by_psnr"] = [name for name, _ in ranked]
    save_record(args.output, record)
    for name, s in ranked:
        print(
            "SET14_RANK",
            name,
            [round(v, 6) for v in s["mean"]],
            "delta=",
            [round(v, 6) for v in s["delta_vs_w0"]],
            "wins=",
            s["psnr_win_tie_loss"],
            flush=True,
        )
    print("SET14_CANDIDATES_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
