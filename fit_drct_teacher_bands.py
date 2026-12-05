"""Fit bounded single- and two-band teacher mixtures on training sources before development scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from scipy.optimize import lsq_linear

from select_drct_large_teacher import IDS, REGIONS, digest, dump, pair
from evaluate_set14 import metrics

Y = np.array([65.481, 128.553, 24.966], dtype=np.float64)/255
KERNEL = np.array([1, 4, 6, 4, 1], dtype=np.float64)/16


def lowpass(x):
    return convolve1d(convolve1d(x, KERNEL, axis=0, mode="reflect"), KERNEL, axis=1, mode="reflect")


def fit(project, dest):
    results = project/"CV_project/results"
    runs = project/"runs"
    ref = json.loads((results/"drct_hat_complement_cpu.json").read_text())
    spec = ref["protocol"]
    folder = runs/"drct-relation-pair"
    for f, k in (("protocol.json","protocol_sha256"),("targets.json","teacher_index_sha256")):
        if digest(folder/f) != spec[k]:
            raise ValueError(f)
    ids = spec["splits"]["train"]
    protocol = json.loads((folder/"protocol.json").read_text())
    targets = json.loads((folder/"targets.json").read_text())
    gt_file = runs/"drct-full64/stream/hr.npy"
    if digest(gt_file) != protocol["stream_sha256"]["hr.npy"] or set(ids).intersection(IDS):
        raise ValueError("Changed input or split")
    gt = np.load(gt_file,mmap_mode="r")
    xs, ys, sources = [], [], {}
    for k in ids:
        f, h = folder/f"{k}.npz", runs/f"hat-complement/{k}.npy"
        if digest(f) != targets[k] or digest(h) != ref["rows"][k]["sha256"]:
            raise ValueError(k)
        with np.load(f) as z:
            four = z["four_rgb"].transpose(1,2,0) @ Y
        hat = np.load(h).transpose(1,2,0) @ Y
        hr = (gt[protocol["steps"][k],0,:,64:-64,64:-64].transpose(1,2,0) @ Y)/255
        diff = hat-four
        smooth = lowpass(diff)
        sl = (slice(4,-4),slice(4,-4))
        y = (hr-four)[sl].ravel()
        scale = np.sqrt(max(np.mean(y*y),1/255**2)*len(y))
        x = np.stack((smooth[sl], (diff-smooth)[sl]),axis=-1).reshape(-1,2)
        xs.append(x/scale)
        ys.append(y/scale)
        sources[k] = {"four_archive_sha256": targets[k],"hat_sha256": ref["rows"][k]["sha256"]}
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    solution = lsq_linear(x,y,bounds=(0,1),tol=1e-12)
    if not solution.success:
        raise ArithmeticError(solution.message)
    common = x.sum(1)
    scalar = float(np.clip(common@y/(common@common),0,1))
    record = {"source_sha256":digest(Path(__file__)), "development_protocol_sha256":digest(dest.parent/"protocol.json"),
              "sources":sources,"hr_sha256":digest(gt_file),"kernel":KERNEL.tolist(),"scalar":scalar,
              "bands":solution.x.tolist(),"gram":(x.T@x).tolist(),"cross":(x.T@y).tolist(),
              "normalized_training_mse":{a:float(np.sum((x@b-y)**2)/len(ids))
                      for a,b in {"four":[0,0],"hat":[1,1],"scalar":[scalar,scalar],"bands":solution.x}.items()}}
    if dest.exists() and json.loads(dest.read_text()) != record:
        raise ValueError("Changed fitted teacher weights")
    dump(dest,record)
    print("scalar",scalar,"bands",solution.x,flush=True)


def evaluate(project, cache, fitted):
    results = project/"CV_project/results"
    selected_file = results/"drct_large_teacher_selection.json"
    selected = json.loads(selected_file.read_text())
    if fitted["source_sha256"] != digest(Path(__file__)) or selected["protocol_sha256"] != fitted["development_protocol_sha256"]:
        raise ValueError("Changed protocol")
    rows = {}
    for k in IDS:
        _, gt, spec = pair(project,k)
        if spec != selected["protocol"]["inputs"][k]:
            raise ValueError(k)
        predictions = []
        for worker,arm in (("drct","flip4"),("hat","hat_l")):
            path = cache/f"{k}-{arm}.npy"
            if digest(path) != selected["runs"][worker]["rows"][k][arm]:
                raise ValueError(path)
            predictions.append(np.load(path).astype(np.float64))
        four, hat = predictions
        delta = hat-four
        low = lowpass(delta)
        blends = {"scalar": four+fitted["scalar"]*delta,
                  "bands": four+fitted["bands"][0]*low+fitted["bands"][1]*(delta-low)}
        row = {r:{} for r in REGIONS}
        for arm, pred in blends.items():
            rgb = np.rint(255*np.clip(pred,0,1)).astype(np.uint8)
            for region,sl in REGIONS.items():
                row[region][arm] = list(map(float,metrics(Image.fromarray(gt[sl,sl]), Image.fromarray(rgb[sl,sl]))))
        rows[k] = row
    base = selected["selected"]
    baseline = "single" if base=="hr" else base
    accept = base != "hr"
    summary = {}
    indices = np.random.default_rng(120215).integers(len(IDS),size=(20000,len(IDS)))
    for region in REGIONS:
        scores = {a:np.array([rows[k][region][a] for k in IDS]) for a in ("bands","scalar")}
        scores["primary"] = np.array([selected["rows"][k][region][baseline] for k in IDS])
        summary[region] = {"means":{a:d.mean(0).tolist() for a,d in scores.items()}, "paired":{}}
        for arm,reference in (("bands","primary"),("bands","scalar"),("scalar","primary")):
            delta = scores[arm]-scores[reference]
            psnr,ssim = delta.mean(0)
            wins = int((delta[:,0]>0).sum())
            summary[region]["paired"][f"{arm}-{reference}"] = {"delta":[psnr,ssim],"psnr_wins":wins,
                    "psnr_ci95":np.quantile(delta[indices,0].mean(1),[.025,.975]).tolist()}
            if arm == "bands" and reference == "primary" and (psnr<.01 or ssim<0 or wins<=len(IDS)//2):
                accept = False
            if arm == "bands" and reference == "scalar" and psnr<.003:
                accept = False
    dump(results/"drct_teacher_band_mixture.json", {"fit":fitted,"primary_result_sha256":digest(selected_file),
         "primary":base,"rows":rows,"summary":summary,"final_teacher":"bands" if accept else base})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("action",choices=["fit","score"])
    args = parser.parse_args()
    cache = args.project/"runs/drct-large-teacher-selection"
    path = cache/"train-band-fit.json"
    if args.action=="fit":
        fit(args.project,path)
    else:
        evaluate(args.project,cache,json.loads(path.read_text()))
