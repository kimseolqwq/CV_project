"""Frozen last-group rotation versus full 180-degree self-ensemble on eight fixed development crops."""
import argparse
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import shifted_mask
from evaluate_set14 import metrics
from fit_drct_relation_pair import load_base
from prepare_drct_directional import configure
from select_drct_large_teacher import digest, dump


def main(project, device):
    configure(device)
    model,_,_=load_base(project)
    ids=tuple(range(803,888,12))
    root=project/"data/DIV2K"
    mask=ms.Tensor(shifted_mask(64,64))
    rows={}
    for n in ids:
        k=f"{n:04d}"
        with Image.open(root/f"DIV2K_valid_LR_bicubic/X4/{k}x4.png") as im:
            x,y=(16*((dim-64)//32) for dim in im.size)
            lr=np.array(im.crop((x,y,x+64,y+64)).convert("RGB"))
        with Image.open(root/f"DIV2K_valid_HR/{k}.png") as im:
            gt=im.crop((4*x,4*y,4*x+256,4*y+256)).convert("RGB")
        inp=ms.Tensor(lr.transpose(2,0,1)[None].astype(np.float32)/255)
        shallow=model.conv_first(inp-model.mean)
        h=model.patch_norm(shallow.transpose(0,2,3,1))
        for group in model.layers[:-1]:
            h=group(h,model.indices,mask)
        g=model.layers[-1]
        orig=g(h,model.indices,mask)
        rot=ops.flip(g(ops.flip(h,(1,2)),model.indices,mask),(1,2))
        def decode(features):
            after=model.conv_after_body(model.norm(features).transpose(0,3,1,2))+shallow
            return model.upsample(model.conv_before_upsample(after))+model.mean
        single=decode(orig)
        last=decode((orig+rot)*.5)
        two=(single+ops.flip(model(ops.flip(inp,(2,3)),mask),(2,3)))*.5
        if n==ids[0]:
            np.testing.assert_allclose(single.asnumpy(),model(inp,mask).asnumpy(),atol=1e-6,rtol=0)
        rows[k]={}
        for arm,output in (("single",single),("last",last),("two",two)):
            rgb=output.asnumpy()[0].transpose(1,2,0)
            if not np.isfinite(rgb).all(): raise ValueError((k,arm))
            png=Image.fromarray(np.rint(255*np.clip(rgb,0,1)).astype(np.uint8))
            rows[k][arm]=list(map(float,metrics(gt,png)))
        print(k,flush=True)
    result={"device":device,"mindspore":ms.__version__,"code_sha256":digest(Path(__file__)),
            "protocol":"64x64 LR window-aligned center, entire 256 HR crop with 4-pixel shave, fixed equal fusion, no training",
            "rows":rows,"mean":{},"delta":{}}
    ref=np.array([r["single"] for r in rows.values()])
    for a in ("single","last","two"):
        v=np.array([r[a] for r in rows.values()])
        result["mean"][a]=v.mean(0).tolist()
        result["delta"][a]={"mean":(v-ref).mean(0).tolist(),"wins":int((v[:,0]>ref[:,0]).sum())}
    dump(project/"CV_project/results/drct_last_group_rotation.json",result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("--device",default="CPU",choices=["CPU","Ascend"])
    a=p.parse_args()
    main(a.project,a.device)
