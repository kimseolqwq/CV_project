"""Test the same routing protocol with RLFN, reusing the expensive candidate error labels."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge
from evaluate_set14 import luminance
from region_pilot import REGIONS, TRAIN, VALID, center, crop, descriptors, digest, load_model, measure, refine
from rlfn_ntire import RLFNNTIRE, predict_rlfn
from score_region_pilot import choose, diagnostic_choices, fit, fit_diagnostics, summarize
from sr_model import CompactSR
from train_div2k import pairs, predict


def transfer(row, lr, hr, compact, rlfn):
    fast = predict_rlfn(rlfn, np.asarray(lr))
    old = predict(compact, np.asarray(lr))
    target = luminance(hr)
    new_sq = (luminance(fast)-target)**2
    old_sq = (luminance(old)-target)**2
    valid = np.zeros_like(old_sq, dtype=bool)
    valid[4:-4, 4:-4] = True
    np.testing.assert_allclose(10*np.log10(255**2/old_sq[valid].mean()),
                               row["compact"]["psnr_y"], atol=1e-7, rtol=0)
    delta_sq = np.where(valid, new_sq-old_sq, 0.0)
    base_mse = new_sq[valid].mean()
    features = descriptors(lr, fast)
    options = {}
    for i, (region, (core, _)) in enumerate(REGIONS.items()):
        gain = row["options"][region]["mse_reduction"] + crop(delta_sq, core, 4).sum()/valid.sum()
        hybrid_mse = base_mse - gain
        if hybrid_mse <= 0:
            raise ValueError("Invalid transferred score")
        options[region] = {"features": features[i].tolist(), "mse_reduction": float(gain),
                           "psnr_y": float(10*np.log10(255**2/hybrid_mse))}
    return {"image": row["image"], "options": options, "rlfn": measure(hr, fast)}, fast, features


def read_source(run, idx, split, paths):
    low, high = paths
    row = json.loads((run/f"{idx:04}.json").read_text())
    if (row["image"], row["split"], row["inputs"]) != (idx, split, {"lr_sha256": digest(low), "hr_sha256": digest(high)}):
        raise ValueError(f"Mismatched inputs for {idx}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["predict", "score"])
    for key in ("run", "data", "compact", "rlfn", "drct", "predictions"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "score" and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output file")
    config = json.loads((args.run/"config.json").read_text())
    if config["compact_sha256"] != digest(args.compact) or config["drct_sha256"] != digest(args.drct):
        parser.error("Source candidates were produced with different checkpoints")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    compact = load_model(CompactSR(), args.compact)
    rlfn = load_model(RLFNNTIRE(), args.rlfn)
    training = []
    files = {int(hr.stem): (lr, hr) for lr, hr in pairs(args.data, "train")}
    for idx in TRAIN:
        row = read_source(args.run, idx, "train", files[idx])
        lr, hr = center(*files[idx])
        changed, _, _ = transfer(row, lr, hr, compact, rlfn)
        training.append(changed)
    selector = fit(training)
    valid_files = {int(hr.stem): (lr, hr) for lr, hr in pairs(args.data, "valid")}
    metadata = {"selector": selector, "rlfn_sha256": digest(args.rlfn), "drct_sha256": config["drct_sha256"]}
    if args.action == "predict":
        if args.predictions.exists():
            parser.error("Use a new predictions directory")
        from tempfile import TemporaryDirectory
        drct = load_model(DRCTLarge(), args.drct)
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.predictions.parent) as temp:
            staging = Path(temp)/"predictions"
            staging.mkdir()
            choices = {}
            for idx in VALID:
                with Image.open(valid_files[idx][0]) as source:
                    x, y = (source.width-64)//2, (source.height-64)//2
                    lr = source.crop((x, y, x+64, y+64)).convert("RGB")
                fast = predict_rlfn(rlfn, np.asarray(lr))
                region = choose(descriptors(lr, fast), selector)
                refine(drct, np.asarray(lr), fast, region).save(staging/f"{idx:04}.png")
                choices[str(idx)] = region
                print(f"Reconstructed {idx:04} from LR", flush=True)
            (staging/"predictions.json").write_text(json.dumps({"config": metadata, "choices": choices}, indent=2)+"\n")
            staging.rename(args.predictions)
        return

    saved = json.loads((args.predictions/"predictions.json").read_text())
    if saved["config"] != metadata:
        raise ValueError("Predictions were made with a different selector or checkpoint")
    rows = []
    diagnostics = fit_diagnostics(training)
    for idx in VALID:
        row = read_source(args.run, idx, "valid", valid_files[idx])
        lr, hr = center(*valid_files[idx])
        changed, _, features = transfer(row, lr, hr, compact, rlfn)
        opt = changed["options"]
        learned = choose(features, selector)
        if saved["choices"][str(idx)] != learned:
            raise ValueError(f"Unexpected region for {idx}")
        edge = max(REGIONS, key=lambda k: opt[k]["features"][0])
        oracle = max(REGIONS, key=lambda k: opt[k]["mse_reduction"])
        with Image.open(args.predictions/f"{idx:04}.png") as image:
            real = measure(hr, image)
        residual = abs(opt[learned]["psnr_y"] - real["psnr_y"])
        if residual > 1e-6:
            raise ValueError(f"Transferred and directly reconstructed scores differ for {idx}: {residual}")
        scores = {"learned": real, "edge": {"psnr_y": opt[edge]["psnr_y"]},
                  "oracle": {"psnr_y": opt[oracle]["psnr_y"]}, "fixed": {"psnr_y": opt["top"]["psnr_y"]},
                  "random": {"psnr_y": float(np.mean([v["psnr_y"] for v in opt.values()]))},
                  "rlfn": changed["rlfn"], "dense_drct": row["dense_drct"]}
        alternatives = diagnostic_choices(changed, diagnostics)
        scores.update({name: {"psnr_y": opt[k]["psnr_y"]} for name, k in alternatives.items()})
        rows.append({"image": idx, "choices": {"learned": learned, "edge": edge, "oracle": oracle, **alternatives},
                     "scores": scores, "options": opt, "analytic_check_abs_db": residual})
    means = {name: {k: float(np.mean([r["scores"][name][k] for r in rows])) for k in vals}
             for name, vals in rows[0]["scores"].items()}
    boot = np.random.default_rng(13).integers(len(rows), size=(10000, len(rows)))
    pairs_to_score = [("learned", "edge"), ("learned", "random"), ("oracle", "edge"),
                      ("learned", "rlfn"), ("learned", "dense_drct"), ("learned", "edge_lut"), ("learned", "lr_only")]
    paired = {f"{a}_minus_{b}": summarize(rows, a, b, boot) for a, b in pairs_to_score}
    out = {"source_config": config, "config": {"fast_model": "rlfn", "rlfn_sha256": digest(args.rlfn),
            "drct_sha256": config["drct_sha256"]}, "selector": selector, "mean": means,
           "paired": paired, "training_ids": list(TRAIN), "validation_ids": list(VALID), "per_image": rows}
    with args.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
