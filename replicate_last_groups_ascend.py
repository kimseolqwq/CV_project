"""Reproduce the three fixed 64-step fine-tunes on Ascend with verified teacher arrays."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from finetune_drct_last_groups import prefix, suffix, train
from prepare_drct_directional import Y, configure
from region_pilot import digest, load_model


def main(prior,assets,out):
    configure("Ascend")
    folded=prior/"teacher-folded.ckpt"
    kernel=prior/"kit/upsample-interior.npz"
    profile=json.loads((prior/"kit/drct_projection_fold_cpu.json").read_text())
    probe=json.loads((prior/"kit/drct_upsample_fold_probe_cpu.json").read_text())
    manifest=json.loads((assets/"training-inputs.json").read_text())
    source=assets/"training-inputs.npz"
    if digest(folded)!=profile["folded_sha256"] or digest(kernel)!=probe["coefficients_sha256"] or digest(source)!=manifest["sha256"]:
        raise ValueError("Inputs do not match the registered experiment")
    model=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),folded),kernel)
    mask=ms.Tensor(shifted_mask(64,64))
    cases=[]
    with np.load(source) as z:
        for i,raw in enumerate(z["lr"]):
            x=ms.Tensor(raw.transpose(2,0,1)[None].astype(np.float32)/255)
            h,s=prefix(model,x,mask)
            if i==0:
                cpu=z["zero"][i]
                pred=suffix(model,h,s,mask).asnumpy()[0,:,64:-64,64:-64].transpose(1,2,0)
                err=float(np.max(np.abs(cpu-pred)))
                direct=model(x,mask).asnumpy()[0,:,64:-64,64:-64].transpose(1,2,0)
                np.testing.assert_allclose(pred,direct,rtol=0,atol=1e-6)
                quantized=[np.rint(255*np.clip(v,0,1)).astype(np.int16) for v in (cpu,pred)]
                print("first CPU/Ascend zero prediction max difference",err,flush=True)
                if np.max(np.abs(quantized[0]-quantized[1]))>1:
                    raise ValueError(err)
            truth=(z["hr"][i]@Y)/255
            ref=z["ensemble"][i]@Y
            scale=float(max(np.mean((z["zero"][i]@Y-truth)**2),1/255**2))
            cases.append((h,s,ms.Tensor(truth.astype(np.float32)[None]),ms.Tensor(ref.astype(np.float32)[None]),ms.Tensor(np.float32(scale))))
            if (i+1)%8==0:
                print("cached device prefix",i+1,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    order=manifest["order"]
    assert len(cases)==32 and order[:32]==order[32:] and sorted(order[:32])==list(range(32))
    spec={"device":"Ascend","mindspore":ms.__version__,"batch_order":order,
          "data_sha256":digest(source),"runner_sha256":digest(Path(__file__)),"weights":digest(folded),
          "cpu_training_sha256":manifest["cpu_training_sha256"]}
    train(out,model,cases,order,spec)
    print("TRAIN_ASCEND_COMPLETE",digest(out/"training.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("prior","assets","output"):
        p.add_argument(n,type=Path)
    a=p.parse_args()
    main(a.prior,a.assets,a.output)
