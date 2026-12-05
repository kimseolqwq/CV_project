"""Compare early fusion of real two-view features with output-space self-ensemble."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from region_pilot import digest, load_model
from select_drct_large_teacher import dump

IDS = (813, 825, 837, 849, 861, 873, 885, 897)
ARMS = ("single", "group", "pre_tail", "output")


def pair(root, key, side):
    with Image.open(root/f"DIV2K_valid_LR_bicubic/X4/{key}x4.png") as im:
        w,h=im.size
        x,y=(16*((v-side)//32) for v in (w,h)) if side else (0,0)
        if min(x,y)<0:
            raise ValueError(key)
        w,h=(side,side) if side else (w,h)
        lr=np.array(im.crop((x,y,x+w,y+h)).convert("RGB"))
    with Image.open(root/f"DIV2K_valid_HR/{key}.png") as im:
        if im.width<4*(x+w) or im.height<4*(y+h):
            raise ValueError(key)
        hr=np.array(im.crop((4*x,4*y,4*(x+w),4*(y+h))).convert("RGB"))
    return lr,hr


def score(hr,pred):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite output")
    h,w=hr.shape[:2]
    pic=np.rint(255*np.clip(pred[:h,:w],0,1)).astype(np.uint8)
    return list(map(float,metrics(Image.fromarray(hr),Image.fromarray(pic))))


def main(a):
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target=a.device)
    if a.device=="CPU":
        ms.set_context(runtime_num_threads=3)
    ref=json.loads(a.reference.read_text())
    for file,key in ((a.folded,"checkpoint_sha256"),(a.kernel,"coefficients_sha256")):
        if digest(file)!=ref[key]:
            raise ValueError(file)
    net=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),a.folded),a.kernel)
    spec={"ids":list(IDS),"lr_side":a.side,"device":a.device,"mindspore":ms.__version__,
          "code_sha256":digest(Path(__file__)),"checkpoint_sha256":ref["checkpoint_sha256"],
          "coefficients_sha256":ref["coefficients_sha256"]}
    record=json.loads(a.out.read_text()) if a.out.exists() else {"spec":spec,"rows":{}}
    if record["spec"]!=spec:
        raise ValueError("Existing experiment uses different settings")
    for n in IDS:
        k=f"{n:04d}"
        if k in record["rows"]:
            continue
        lr,gt=pair(a.data,k,a.side)
        pad=reflect_pad_rgb(lr)
        x=ms.Tensor(pad.transpose(2,0,1)[None].astype(np.float32)/255)
        mask=ms.Tensor(shifted_mask(*pad.shape[:2]))
        def extract(inp):
            shallow=net.conv_first(inp-net.mean)
            f=net.patch_norm(shallow.transpose(0,2,3,1))
            for layer in net.layers:
                f=layer(f,net.indices,mask)
            return f,shallow
        def before_tail(f,s):
            return net.conv_before_upsample(net.conv_after_body(net.norm(f).transpose(0,3,1,2))+s)
        def tail(f):
            return net.upsample(f)+net.mean
        f0,s0=extract(x)
        f1,s1=extract(ops.flip(x,(2,3)))
        aligned=ops.flip(f1,(1,2))
        p0,p1=before_tail(f0,s0),before_tail(f1,s1)
        y0=tail(p0)
        p1_aligned=ops.flip(p1,(2,3))
        # A rotated feature grid still sees direction-specific reconstruction filters.
        predictions={"single":y0,
                     "group":tail(before_tail((f0+aligned)*.5,(s0+ops.flip(s1,(2,3)))*.5)),
                     "pre_tail":tail((p0+p1_aligned)*.5),
                     "output":(y0+ops.flip(tail(p1),(2,3)))*.5}
        if n==IDS[0]:
            check=net(x,mask)
            if float(np.max(np.abs(y0.asnumpy()-check.asnumpy())))>1e-5:
                raise ValueError("Single-view path mismatch")
        row={"lr_hw":list(lr.shape[:2]),"scores":{}}
        for arm, sr in predictions.items():
            row["scores"][arm]=score(gt,sr.asnumpy()[0].transpose(1,2,0))
        record["rows"][k]=row
        dump(a.out,record)
        print(k,row["scores"],flush=True)
    v={arm:np.array([r["scores"][arm] for r in record["rows"].values()]) for arm in ARMS}
    record["mean"]={arm:x.mean(0).tolist() for arm,x in v.items()}
    record["paired"]={}
    for arm,x in v.items():
        d=x-v["single"]
        record["paired"][arm]={"delta":d.mean(0).tolist(),"psnr_wins":int(sum(d[:,0]>0))}
    dump(a.out,record)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","folded","kernel","reference","out"):
        p.add_argument(arg,type=Path)
    p.add_argument("--device",choices=("CPU","Ascend"),default="CPU")
    p.add_argument("--side",type=int,choices=(0,64,96,128),default=0)
    main(p.parse_args())
