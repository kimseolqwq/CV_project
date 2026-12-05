"""Recover 64 HAT-L luminance targets for DRCT training from verified floating-point caches."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from probe_hat_complement import digest, load_hat
from select_drct_large_teacher import dump
from train_hat_spatial_branch import training_inputs, tensor


@torch.inference_mode()
def main(project):
    torch.set_num_threads(2)
    results = project/"CV_project/results"
    runs = project/"runs"
    chosen = results/"drct_teacher_band_mixture.json"
    if json.loads(chosen.read_text())["final_teacher"] != "hat_l":
        raise ValueError("This pack corresponds to the single HAT-L teacher")
    earlier = json.loads((results/"hat_spatial_branch_cpu.json").read_text())
    journal = runs/"hat-spatial-branch/cache.json"
    if digest(journal) != earlier["train_manifest_sha256"]:
        raise ValueError("Changed feature/target cache")
    samples = json.loads(journal.read_text())["train"]
    proto_path = runs/"drct-relation-pair/protocol.json"
    if digest(proto_path) != earlier["spec"]["protocol"]:
        raise ValueError("Changed data split")
    proto = json.loads(proto_path.read_text())
    previous = json.loads((results/"drct_hat_complement_cpu.json").read_text())
    coef = np.array([65.481,128.553,24.966], dtype=np.float64) / 255
    folder = runs/"drct-hat-l-training"
    folder.mkdir(parents=True,exist_ok=True)
    data = {name:[] for name in ("lr","hr_center","teacher_y")}
    keys = []
    max_diff = {}
    model = None
    for k, lr, hr, pos in training_inputs(project,proto):
        old = runs/f"hat-spatial-branch/train-{k}.npz"
        if digest(old) != samples[k]["sha256"]:
            raise ValueError(k)
        import hashlib
        if samples[k]["input"] != {**pos, "lr_sha256":hashlib.sha256(lr.tobytes()).hexdigest(),
                                   "hr_sha256":hashlib.sha256(hr.tobytes()).hexdigest()}:
            raise ValueError("Changed source/crop")
        truth = hr[64:-64,64:-64].copy()
        with np.load(old) as z:
            # (base - hr) - (base - teacher) = teacher - hr on the same Y scale.
            y = ((truth @ coef)/255 + z["hr_error"][0] - z["teacher_error"][0]).astype(np.float32)
        ref = None
        if k in proto["train"]:
            source = runs/f"hat-complement/{k}.npy"
            if digest(source) != previous["rows"][k]["sha256"]:
                raise ValueError(source)
            ref = np.load(source).transpose(1,2,0) @ coef
        elif model is None:
            model, _ = load_hat(project/"references")
            ref = model(tensor(lr))[0,:,64:-64,64:-64].permute(1,2,0).numpy() @ coef
        if ref is not None:
            max_diff[k] = float(np.max(np.abs(y-ref)))
            if max_diff[k] > 3e-5:
                raise ValueError(f"{k}: teacher-channel reconstruction error {max_diff[k]}")
        if not np.isfinite(y).all():
            raise ValueError(k)
        for name, value in (("lr",lr),("hr_center",truth),("teacher_y",y)):
            data[name].append(value)
        keys.append(k)
    if len(set(keys)) != 64 or set(keys) != set(samples) or set(keys).intersection(proto["hold"]):
        raise ValueError("Training split changed")
    dest = folder/"train64.npz"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,ids=np.array(keys), **{k:np.stack(v) for k,v in data.items()})
    tmp.replace(dest)
    record = {"selected_teacher":"hat_l","selection_sha256":digest(chosen),"source_sha256":digest(Path(__file__)),
              "generator_sha256":digest(Path(__file__).with_name("train_hat_spatial_branch.py")),
              "original_training_cache_sha256":digest(journal),"archive_sha256":digest(dest),
              "ids":keys,"input":"64x64 LR RGB uint8, HWC","truth":"central 128x128 HR RGB uint8, HWC",
              "teacher":"central 128x128, float32, Y = (65.481R + 128.553G + 24.966B)/255 for RGB in [0,1], no offset",
              "reference_max_abs_y":max_diff,"max_abs_y":max(max_diff.values())}
    dump(results/"drct_hat_training_targets.json",record)
    print("verified",len(max_diff),"max error",record["max_abs_y"],"bytes",dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    main(parser.parse_args().project)
