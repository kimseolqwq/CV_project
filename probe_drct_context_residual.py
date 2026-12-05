"""Test signed HR residuals with 64 or 128 distinct training sources and matched context."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np

from drct_l import DRCTLarge, predict_drct_float
from pilot_drct_head import save_record
from probe_drct_hr_residual import BATCH, SEED, STEPS, scores, train_heads
from region_pilot import digest, load_model
from train_div2k import load_pair


def collect(data, model, cache, indices, split, entries):
    samples = []
    side = 96 if split == "valid" else 64
    for i in indices:
        key = f"{i:04d}"
        low, high = load_pair(data/f"DIV2K_{split}_LR_bicubic/X4"/f"{key}x4.png",
                              data/f"DIV2K_{split}_HR"/f"{key}.png")
        rng = np.random.default_rng(1129 + i)
        if split == "valid":
            y, x = [16*((s-side)//32) for s in low.shape[:2]]
        else:
            y, x = [16*int(rng.integers((s-side)//16 + 1)) for s in low.shape[:2]]
        low = np.ascontiguousarray(low[y:y+side, x:x+side])
        high = np.ascontiguousarray(high[4*y:4*(y+side), 4*x:4*(x+side)])
        identity = {"lr_yx": [y,x], "lr_side":side, "lr_sha256":hashlib.sha256(low).hexdigest(),
                    "hr_sha256":hashlib.sha256(high).hexdigest()}
        path = cache / f"{key}.npy"
        row = entries.get(key, {})
        if path.exists() and row.get("crop") == identity and row.get("prediction_sha256") == digest(path):
            base = np.load(path)
        else:
            base = predict_drct_float(model, low).transpose(2, 0, 1)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, base)
            tmp.replace(path)
            entries[key] = {"crop": identity, "prediction_sha256": digest(path)}
            save_record(cache/"predictions.json", entries)
        samples.append((low.transpose(2,0,1), high.transpose(2,0,1), base))
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","folded","previous","cache","output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prev = json.loads(a.previous.read_text())
    if digest(a.folded) != prev["folded_sha256"]:
        raise ValueError("folded checkpoint differs")
    excluded = set(prev["fit_source_ids"]) | {r["source"] for r in prev["hold"]}
    pool = [i for i in range(1,801) if f"{i:04d}" not in excluded]
    ordered = np.random.default_rng(1129).permutation(pool)[:160].tolist()
    valid = list(range(806,901,6))
    protocol = {"folded_sha256":prev["folded_sha256"], "prior_sha256":digest(a.previous),
                "mindspore":ms.__version__, "device":"CPU", "train":ordered[:128],
                "hold":ordered[128:], "validation":valid, "seed":SEED, "steps":STEPS,
                "cells_per_step":BATCH, "lr":0.002, "train_context_lr":64, "valid_context_lr":96,
                "halo_lr":16, "gate":{"min_mean_psnr_gain":0.01,"strict_majority":True,
                "min_ssim_gain":0,"nonlinear_must_beat_linear_mean_psnr":True},
                "implementation":{n:digest(Path(__file__).with_name(n)) for n in
                                  ("drct_l.py","probe_drct_hr_residual.py",Path(__file__).name)}}
    a.cache.mkdir(parents=True,exist_ok=True)
    spec = a.cache/"protocol.json"
    if spec.exists() and json.loads(spec.read_text()) != protocol:
        raise ValueError("different cache protocol")
    if a.output.exists():
        raise ValueError("result already exists")
    save_record(spec,protocol)
    index = a.cache/"predictions.json"
    entries = json.loads(index.read_text()) if index.exists() else {}
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=2)
    ms.set_seed(SEED)
    model = load_model(DRCTLarge(fold_projections=True),a.folded)
    train = collect(a.data,model,a.cache,ordered[:128],"train",entries)
    hold = collect(a.data,model,a.cache,ordered[128:],"train",entries)
    validation = collect(a.data,model,a.cache,valid,"valid",entries)
    del model
    template = nn.Dense(24,32)
    init = (template.weight.asnumpy().copy(),template.bias.asnumpy().copy())
    heads, weights = {}, {}
    for n in (64,128):
        low, high, base = zip(*train[:n])
        trained = train_heads([x[:,16:-16,16:-16] for x in low],
                              [x[:,64:-64,64:-64] for x in high],
                              [x[:,64:-64,64:-64] for x in base], initial_hidden=init)
        for name, head in trained.items():
            label = f"{name}{n}"
            heads[label] = head
            path = a.cache/f"{label}.ckpt"
            ms.save_checkpoint(head, str(path))
            weights[label] = digest(path)
    rec = {**protocol, "head_sha256":weights, "predictions_index_sha256":digest(index),
           "parameters":{k:sum(p.size for p in m.trainable_params()) for k,m in heads.items()}}
    for arm, ids, samples in (("fit_rows",ordered[:128],train),("hold_rows",ordered[128:],hold),
                              ("valid_rows",valid,validation)):
        rows = {}
        for i, (low, high, base) in zip(ids,samples):
            key = f"{i:04d}"
            values = scores(low,high,base,heads,halo=64)
            # An exact reconstruction is recorded explicitly and never silently omitted.
            rows[key] = {name:[v if np.isfinite(v) else str(v) for v in pair] for name,pair in values.items()}
        rec[arm] = rows
    save_record(a.output,rec)


if __name__ == "__main__":
    main()
