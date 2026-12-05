"""Cache the frozen DRCT body once for matched HAT-L distillation endpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import shifted_mask
from fit_drct_relation_pair import load_base
from pilot_drct_head import body
from select_drct_large_teacher import digest, dump

SEED = 120220
VALID = [f"{n:04d}" for n in range(803,894,6)]
Y = np.array([65.481,128.553,24.966],np.float64)/255


def archive(project):
    path = project/"runs/drct-hat-l-training/train64.npz"
    ref = json.loads((project/"CV_project/results/drct_hat_training_targets.json").read_text())
    if digest(path) != ref["archive_sha256"] or ref["archive_sha256"] != "8053cff5ebdd0326466cd7ab7e3b4e4dbcafdf58c497dc642aeea6336b744eb7":
        raise ValueError("Training data mismatch")
    with np.load(path) as z:
        data = dict(z)
    if data["ids"].tolist() != ref["ids"] or len(set(ref["ids"])) != 64 or set(ref["ids"]).intersection(VALID):
        raise ValueError("Training sources mismatch")
    return data


def development(project,k):
    root = project/"data/DIV2K"
    with Image.open(root/f"DIV2K_valid_LR_bicubic/X4/{k}x4.png") as im:
        x,y = [16*((v-96)//32) for v in im.size]
        if min(x,y)<0:
            raise ValueError(k)
        lr = np.array(im.crop((x,y,x+96,y+96)).convert("RGB"))
    box = (4*x,4*y,4*x+384,4*y+384)
    with Image.open(root/f"DIV2K_valid_HR/{k}.png") as im:
        if box[2]>im.width or box[3]>im.height:
            raise ValueError(k)
        hr = np.array(im.crop(box).convert("RGB"))
    return lr,hr


def configure(device):
    ms.set_context(device_target=device, mode=ms.PYNATIVE_MODE)
    if device == "CPU":
        ms.set_context(runtime_num_threads=3)


def prepare(project,device):
    configure(device)
    cache = project/"runs/drct-directional-student"
    cache.mkdir(parents=True,exist_ok=True)
    data = archive(project)
    keys = data["ids"].tolist()
    old = json.loads((project/"CV_project/results/drct_large_teacher_selection.json").read_text())["protocol"]["ids"]
    assert not set(VALID).intersection(old)
    model,_,_ = load_base(project)
    source = {"implementation":digest(Path(__file__)),"device":device,"mindspore":ms.__version__,
              "parity_reference":digest(project/"CV_project/results/drct_polyphase_parity_cpu.json"),
              "training_targets":digest(project/"CV_project/results/drct_hat_training_targets.json"),
              "train":keys,"valid":VALID}
    path = cache/"features.json"
    record = json.loads(path.read_text()) if path.exists() else {"spec":source,"rows":{}}
    if record["spec"] != source:
        raise ValueError("Feature protocol changed")
    for split, ids in (("train",keys),("valid",VALID)):
        for i,k in enumerate(ids):
            lr,hr = (data["lr"][i],data["hr_center"][i]) if split=="train" else development(project,k)
            name = f"{split}-{k}"
            file = cache/(name+".npz")
            info = {"lr_sha256":hashlib.sha256(lr).hexdigest(),"hr_sha256":hashlib.sha256(hr).hexdigest()}
            saved = record["rows"].get(name)
            if saved and saved["input"]==info and file.exists() and digest(file)==saved["sha256"]:
                continue
            h = lr.shape[0]
            mask = ms.Tensor(shifted_mask(h,h))
            x = lr.transpose(2,0,1)[None].astype(np.float32)/255
            f = body(model,x,mask,12)
            pred = (model.upsample(model.conv_before_upsample(f))+model.mean).asnumpy()[0]
            f = f.asnumpy()[0]
            if split=="train":
                f = f[:,13:-13,13:-13]
                pred = pred[:,64:-64,64:-64]
            if not np.isfinite(f).all() or not np.isfinite(pred).all():
                raise ValueError(name)
            tmp = file.with_suffix(".tmp")
            with tmp.open("wb") as out:
                np.savez(out,features=f,zero=pred)
            tmp.replace(file)
            record["rows"][name] = {"input":info,"sha256":digest(file)}
            dump(path,record)
            print(name,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--device",choices=["CPU","Ascend"],default="CPU")
    a=p.parse_args()
    prepare(a.project,a.device)
