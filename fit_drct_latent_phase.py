"""Fit a phase-specific luminance correction and absorb it into the deployed LR kernel."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from drct_polyphase_tail import PolyphaseTail
from evaluate_set14 import metrics
from pilot_drct_head import body, save_record
from probe_drct_hr_residual import LUMA, phases, unphase
from probe_drct_normalized_y import image
from region_pilot import digest, load_model

RIDGE = 0.1


def pixels(data, key, kind, crop):
    split = "valid" if int(key) > 800 else "train"
    y, x = crop["lr_yx"]
    side = crop["lr_side"]
    if kind == "lr":
        path = data / f"DIV2K_{split}_LR_bicubic/X4" / f"{key}x4.png"
        scale = 1
    else:
        path = data / f"DIV2K_{split}_HR" / f"{key}.png"
        scale = 4
    with Image.open(path) as im:
        rgb = np.array(im.crop((x*scale,y*scale,(x+side)*scale,(y+side)*scale)).convert("RGB"))
    if hashlib.sha256(rgb).hexdigest() != crop[f"{kind}_sha256"]:
        raise ValueError(f"{key} {kind}: crop mismatch")
    return rgb


def extract(a, base_index, manifest, model):
    path = a.cache / "features.json"
    record = json.loads(path.read_text()) if path.exists() else {"source":manifest, "rows":{}}
    if record["source"] != manifest:
        raise ValueError("incompatible feature cache")
    for key, sample in base_index.items():
        lr = pixels(a.data,key,"lr",sample["crop"])
        array = a.cache / f"{key}.npy"
        if array.exists() and record["rows"].get(key) == digest(array):
            continue
        x = lr.transpose(2,0,1)[None].astype(np.float32)/255
        mask = ms.Tensor(shifted_mask(*lr.shape[:2]))
        feat = model.conv_before_upsample(body(model,x,mask,12)).asnumpy()[0]
        if feat.shape != (64,*lr.shape[:2]) or not np.isfinite(feat).all():
            raise ValueError(key)
        tmp = array.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f,feat)
        tmp.replace(array)
        record["rows"][key] = digest(array)
        save_record(path,record)
        if len(record["rows"]) % 16 == 0:
            print("features", len(record["rows"]), flush=True)


def fit(a, keys, index):
    gram = np.zeros((65,65),np.float64)
    cross = np.zeros((65,16),np.float64)
    for n in keys:
        key = f"{n:04d}"
        crop = index[key]["crop"]
        gt = pixels(a.data,key,"hr",crop).astype(np.float64)/255
        base = np.load(a.context / f"{key}.npy").transpose(1,2,0)
        y = phases((gt-base) @ LUMA)[17:-17,17:-17].reshape(-1,16)
        f = np.load(a.cache / f"{key}.npy")[:,17:-17,17:-17].reshape(64,-1).T
        x = np.column_stack((f, np.ones(len(f))))
        weight = 1 / (len(f)*max(np.mean(y*y),1/255**2))
        gram += weight*(x.T@x)
        cross += weight*(x.T@y)
    # Centering keeps the intercept outside the ridge penalty.
    centered = gram[:-1,:-1]-np.outer(gram[:-1,-1],gram[-1,:-1])/gram[-1,-1]
    lam = RIDGE*np.trace(centered)/64
    gram[:-1,:-1] += lam*np.eye(64)
    return np.linalg.solve(gram,cross), float(lam)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","context","prior","folded","coeff","probe","cache","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("result already exists")
    d = json.loads(a.prior.read_text())
    idxfile = a.context/"predictions.json"
    index = json.loads(idxfile.read_text())
    probe = json.loads(a.probe.read_text())
    if (digest(idxfile) != d["predictions_index_sha256"] or digest(a.folded) != d["folded_sha256"]
            or probe["folded_sha256"] != d["folded_sha256"] or probe["coefficients_sha256"] != digest(a.coeff)):
        raise ValueError("source mismatch")
    if len(set(d["train"]+d["hold"]+d["validation"])) != len(index) or len(index)!=176:
        raise ValueError("split mismatch")
    for key,sample in index.items():
        if digest(a.context/f"{key}.npy") != sample["prediction_sha256"]:
            raise ValueError(key)
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=4)
    model = load_model(DRCTLarge(fold_projections=True),a.folded)
    a.cache.mkdir(parents=True,exist_ok=True)
    manifest = {"folded_sha256":d["folded_sha256"],"index_sha256":digest(idxfile),"mindspore":ms.__version__,
                "body_source":digest(Path(__file__).with_name("pilot_drct_head.py")),
                "backbone_source":digest(Path(__file__).with_name("drct_l.py"))}
    extract(a,index,manifest,model)
    solution, lam = fit(a,d["train"],index)
    with np.load(a.coeff) as src:
        w,b = src["weight"],src["bias"]
    new_w = w.copy()
    new_w[:,:,2,2] += np.tile(solution[:64].T,(3,1))
    new_b = (b + np.tile(solution[64],3)).astype(np.float32)
    merged_file = a.cache/"interior-hr-phase.npz"
    np.savez(merged_file,weight=new_w,bias=new_b)
    tails = [PolyphaseTail(model.upsample,model.conv_last,weights,bias) for weights,bias in ((w,b),(new_w,new_b))]
    result = {**manifest, "ridge_scale":RIDGE, "ridge_absolute":lam,"correction_coefficients":solution.tolist(),
              "train_ids":d["train"],"hold_ids":d["hold"],"valid_ids":d["validation"],
              "merged_sha256":digest(merged_file),"feature_index_sha256":digest(a.cache/"features.json"),
              "gate":{"min_mean_psnr_gain":0.01,"strict_majority":True,"min_ssim_gain":0},
              "splits":{}}
    for split,keys,old_rows in (("fit",d["train"],"fit_rows"),("hold",d["hold"],"hold_rows"),
                                ("validation",d["validation"],"valid_rows")):
        rows = {}
        for n in keys:
            key = f"{n:04d}"
            feat = np.load(a.cache/f"{key}.npy")
            tensor = ms.Tensor(feat[None])
            if split=="fit" and n==keys[0]:
                old,new = [tail(tensor).asnumpy()[0]+model.mean.asnumpy()[0] for tail in tails]
                explicit = old.copy()
                residual = unphase(feat.transpose(1,2,0)@solution[:64]+solution[64])
                explicit[:,8:-8,8:-8] += residual[None,8:-8,8:-8]
                parity = float(np.max(abs(new-explicit)))
                source_gap = float(np.max(abs(old-np.load(a.context/f"{key}.npy"))))
                if max(parity,source_gap)>1e-5:
                    raise ValueError(f"fold parity {parity}; source parity {source_gap}")
                result.update(training_fold_error=parity,training_source_error=source_gap)
            # The valid conv already removes two LR cells on each side.
            # For a 16-LR halo, strip the remaining 14 LR cells of its output.
            preds = [tail.interior(tensor).asnumpy()[0,:,56:-56,56:-56]+model.mean.asnumpy()[0] for tail in tails]
            hr = pixels(a.data,key,"hr",index[key]["crop"])[64:-64,64:-64]
            ref = Image.fromarray(hr)
            row = {name:list(map(float,metrics(ref,image(rgb)))) for name,rgb in zip(("zero","merged"),preds)}
            old = d[old_rows][key]
            row.update(previous_zero=old["base"],output_linear128=old["linear128"],output_nonlinear128=old["nonlinear128"])
            rows[key] = row
        result["splits"][split] = rows
    save_record(a.output,result)


if __name__=="__main__":
    main()
