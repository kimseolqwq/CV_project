"""Score frozen endpoints and time the original and polyphase models on Ascend."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from region_pilot import digest, load_model
from train_div2k import load_pair

IDS=("0811","0841","0871","0891")
ARMS=("head_hr","groups_hr","groups_teacher")


def main(old,new,out):
    ms.set_context(device_target="Ascend",mode=ms.PYNATIVE_MODE)
    teacher=old/"drct-l-ema.ckpt"
    folded=old/"teacher-folded.ckpt"
    kernel=old/"kit/upsample-interior.npz"
    ref=json.loads((old/"kit/drct_projection_fold_cpu.json").read_text())
    head=json.loads((new/"training.json").read_text())
    for p,sha in ((teacher,ref["original_sha256"]),(folded,ref["folded_sha256"]),
                  (kernel,"e29468442a97c2cf7a3faca9d34204398a61933ba370176fd83ebd6161459538")):
        if digest(p)!=sha:
            raise ValueError(p)
    for a in ARMS:
        if digest(new/f"{a}.npz")!=head["arms"][a]["sha256"]:
            raise ValueError(a)
    raw=load_model(DRCTLarge(),teacher)
    model=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),folded),kernel)
    params=dict(model.parameters_and_names())
    for i in range(3):
        for name,param in model.layers[9+i].parameters_and_names():
            params[f"{i}.{name}"]=param
    init={}
    states={}
    for a in ARMS:
        with np.load(new/f"{a}.npz") as w:
            states[a]=dict(w)
        for k in states[a]:
            init.setdefault(k,params[k].asnumpy().copy())
    def apply_state(state):
        for k,v in state.items():
            params[k].set_data(ms.Tensor(v))
    record={"device":"Ascend","mindspore":ms.__version__,"code_sha256":digest(Path(__file__)),
            "training_sha256":digest(new/"training.json"),
            "weights":{p.name:digest(p) for p in (teacher,folded,kernel)},"rows":{}}
    out.mkdir(exist_ok=True,parents=True)
    path=out/"last_three_ascend.json"
    if path.exists():
        old_record=json.loads(path.read_text())
        if any(old_record[k]!=v for k,v in record.items() if k!="rows"):
            raise ValueError("Changed protocol")
        record=old_record
    def commit():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2,allow_nan=False))
        tmp.replace(path)
    for k in IDS:
        if k in record["rows"]:
            continue
        lr,hr=load_pair(new/f"val/DIV2K_valid_LR_bicubic/X4/{k}x4.png",new/f"val/DIV2K_valid_HR/{k}.png")
        gt=Image.fromarray(hr)
        lr_digest=hashlib.sha256(lr.tobytes()).hexdigest()
        if lr_digest!=json.loads((new/"images.json").read_text())[k]["lr"] or hashlib.sha256(hr.tobytes()).hexdigest()!=json.loads((new/"images.json").read_text())[k]["hr"]:
            raise ValueError(k)
        row={"lr_hw":list(lr.shape[:2]),"times":{},"scores":{},"memory":{}}
        apply_state(init)
        for i in range((2+6) if k=="0811" else 1):
            timings=("original","zero") if i%2==0 else ("zero","original")
            for a in timings:
                runner=raw if a=="original" else model
                ms.runtime.synchronize()
                start=perf_counter()
                pred=predict_drct(runner,lr)
                ms.runtime.synchronize()
                dur=1000*(perf_counter()-start)
                if k=="0811" and i>=2:
                    row["times"].setdefault(a,[]).append(dur)
                row["scores"][a]=list(map(float,metrics(gt,pred)))
        for a in ARMS:
            apply_state(init)
            apply_state(states[a])
            pred=predict_drct(model,lr)
            row["scores"][a]=list(map(float,metrics(gt,pred)))
        record["rows"][k]=row
        commit()
        print(k,row,flush=True)
    record["means"]={a:np.mean([v["scores"][a] for v in record["rows"].values()],axis=0).tolist()
                    for a in ("original","zero",*ARMS)}
    commit()
    print("ASCEND_COMPLETE",digest(path),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("prior_assets","experiment","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    main(a.prior_assets,a.experiment,a.output)
