"""Compare frozen x4 teachers on source-paired, registered 128-LR development images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_set14 import metrics


IDS = tuple(f"{n:04d}" for n in range(802, 891, 8))
ARMS = ("single", "flip4", "hat_l")
REGIONS = {"full": slice(None), "center": slice(128, 384)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def pair(project, key):
    root = project / "data/DIV2K"
    with Image.open(root / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png") as image:
        w, h = image.size
        x, y = [16*((n-128)//32) for n in (w, h)]
        if min(x,y) < 0:
            raise ValueError(key)
        lr = np.array(image.crop((x, y, x+128, y+128)).convert("RGB"))
    with Image.open(root / f"DIV2K_valid_HR/{key}.png") as image:
        if image.width < 4*w or image.height < 4*h:
            raise ValueError("Truncated HR")
        hr = np.array(image.crop((4*x, 4*y, 4*x+512, 4*y+512)).convert("RGB"))
    info = {"lr_xy": [x,y], "lr_sha256": hashlib.sha256(lr).hexdigest(), "hr_sha256": hashlib.sha256(hr).hexdigest()}
    return lr, hr, info


def lock(project, cache):
    parity = json.loads((project/"CV_project/results/drct_polyphase_parity_cpu.json").read_text())
    refs = {"runs/drct-fold-projections/teacher-folded.ckpt": parity["checkpoint_sha256"],
            "runs/drct-fold-projections/upsample-interior.npz": parity["coefficients_sha256"]}
    hat = json.loads((project/"CV_project/results/drct_hat_complement_cpu.json").read_text())["protocol"]
    refs.update({"references/HAT-L_SRx4_ImageNet-pretrain.pth": hat["weight_sha256"],
                 "references/HAT/hat/archs/hat_arch.py": hat["arch_sha256"],
                 "references/HAT/options/test/HAT-L_SRx4_ImageNet-pretrain.yml": hat["config_sha256"]})
    for path, sha in refs.items():
        if digest(project/path) != sha:
            raise ValueError(path)
    code = Path(__file__).parent
    sources = {name: digest(code/name) for name in [Path(__file__).name, "drct_l.py", "drct_polyphase_tail.py",
                                                     "probe_hat_complement.py", "evaluate_set14.py", "measure_drct_views.py"]}
    spec = {"ids": IDS, "inputs": {k: pair(project,k)[2] for k in IDS}, "weights": refs, "code": sources}
    dest = cache/"protocol.json"
    if dest.exists():
        if json.loads(dest.read_text()) != json.loads(json.dumps(spec)):
            raise ValueError("Changed protocol")
    else:
        dump(dest, spec)


def make_predictor(project, worker, device):
    if worker == "hat":
        import torch
        from probe_hat_complement import load_hat
        torch.set_num_threads(3)
        net, _ = load_hat(project/"references")

        @torch.inference_mode()
        def predict(lr):
            x = torch.from_numpy(lr.transpose(2,0,1).copy()[None]).float()/255
            yield "hat_l", net(x)[0].permute(1,2,0).numpy().copy()
        return predict, {"device": "CPU", "torch": str(torch.__version__)}
    import mindspore as ms
    from drct_l import DRCTLarge, predict_drct_float
    from drct_polyphase_tail import install_polyphase_tail
    from measure_drct_views import transform
    from region_pilot import load_model
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=device)
    if device == "CPU":
        ms.set_context(runtime_num_threads=3)
    folder = project/"runs/drct-fold-projections"
    net = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folder/"teacher-folded.ckpt"),
                                 folder/"upsample-interior.npz")

    def predict(lr):
        single = predict_drct_float(net, lr)
        yield "single", single
        total = single.astype(np.float64)
        for fy, fx in ((False,True), (True,False), (True,True)):
            turned = transform(lr, False, fy, fx)
            output = predict_drct_float(net, turned)
            total += transform(output, False, fy, fx, inverse=True)
        yield "flip4", (total/4).astype(np.float32)
    return predict, {"device": device, "mindspore": ms.__version__}


def run(project, cache, worker, device):
    lock(project, cache)
    spec = json.loads((cache/"protocol.json").read_text())
    predict, backend = make_predictor(project, worker, device)
    dest = cache/f"{worker}.json"
    meta = {"protocol_sha256": digest(cache/"protocol.json"), "backend": backend}
    journal = json.loads(dest.read_text()) if dest.exists() else {"meta": meta, "rows": {}}
    if journal["meta"] != meta:
        raise ValueError("Changed backend or inputs")
    for key in IDS:
        lr, _, info = pair(project, key)
        if info != spec["inputs"][key]:
            raise ValueError(key)
        arms = ("hat_l",) if worker == "hat" else ("single", "flip4")
        row = journal["rows"].setdefault(key, {})
        if all(a in row and (cache/f"{key}-{a}.npy").exists() and digest(cache/f"{key}-{a}.npy") == row[a] for a in arms):
            continue
        for a, pred in predict(lr):
            if pred.shape != (512,512,3) or not np.isfinite(pred).all():
                raise ValueError((key, a))
            fp = cache/f"{key}-{a}.npy"
            tmp = fp.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.save(out,pred)
            tmp.replace(fp)
            row[a] = digest(fp)
        dump(dest, journal)
        print(key, worker, flush=True)


def score(project, cache):
    lock(project, cache)
    spec = json.loads((cache/"protocol.json").read_text())
    journals = {w:json.loads((cache/f"{w}.json").read_text()) for w in ("hat","drct")}
    for journal in journals.values():
        if journal["meta"]["protocol_sha256"] != digest(cache/"protocol.json") or set(journal["rows"]) != set(IDS):
            raise ValueError("Incomplete run or changed protocol")
    rows = {}
    for key in IDS:
        _, hr, info = pair(project,key)
        if info != spec["inputs"][key]:
            raise ValueError(key)
        row = {r:{} for r in REGIONS}
        for a in ARMS:
            path = cache/f"{key}-{a}.npy"
            expected = journals["hat" if a=="hat_l" else "drct"]["rows"][key][a]
            if digest(path) != expected:
                raise ValueError(path)
            rgb = np.rint(np.clip(np.load(path),0,1)*255).astype(np.uint8)
            for region, sl in REGIONS.items():
                row[region][a] = [float(x) for x in metrics(Image.fromarray(hr[sl,sl]), Image.fromarray(rgb[sl,sl]))]
        rows[key] = row
    summary = {}
    indices = np.random.default_rng(120215).integers(len(IDS),size=(20000,len(IDS)))
    eligible = set(ARMS[1:])
    for region in REGIONS:
        arr = {a:np.array([rows[k][region][a] for k in IDS]) for a in ARMS}
        means = {a:v.mean(0).tolist() for a,v in arr.items()}
        comparisons = {}
        for a,b in [("flip4","single"),("hat_l","single"),("hat_l","flip4")]:
            delta = arr[a]-arr[b]
            gain, ssim = delta.mean(0)
            wins = int((delta[:,0]>0).sum())
            comparisons[f"{a}-{b}"] = {"delta": [gain,ssim], "psnr_wins": wins,
                                        "psnr_median": np.median(delta[:,0]),
                                        "psnr_ci95": np.quantile(delta[indices,0].mean(1),[.025,.975]).tolist()}
            if b=="single" and (gain < .01 or wins <= len(IDS)//2 or ssim < 0):
                eligible.discard(a)
        summary[region] = {"means":means, "paired":comparisons}
    selected = max(sorted(eligible),key=lambda a:summary["full"]["means"][a][0]) if eligible else "hr"
    result = {"protocol":spec,"protocol_sha256":digest(cache/"protocol.json"), "runs":journals,
              "rows":rows,"summary":summary,"eligible":sorted(eligible),"selected":selected}
    dump(project/"CV_project/results/drct_large_teacher_selection.json", result)
    print(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("action",choices=["lock","drct","hat","score"])
    parser.add_argument("--device",choices=["CPU","Ascend"],default="CPU")
    args = parser.parse_args()
    cache = args.project/"runs/drct-large-teacher-selection"
    cache.mkdir(parents=True,exist_ok=True)
    if args.action == "lock":
        lock(args.project,cache)
    elif args.action == "score":
        score(args.project,cache)
    else:
        run(args.project,cache,args.action,args.device)
