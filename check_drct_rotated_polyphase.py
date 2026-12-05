"""Verify spatial-kernel and subpixel-phase conjugation for a 180-degree rotated second view."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from pilot_drct_head import body
from probe_drct_true_rotation_fusion import pair, score
from region_pilot import digest, load_model
from select_drct_large_teacher import dump


def main(project):
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=3)
    ckpt=project/"runs/drct-fold-projections/teacher-folded.ckpt"
    kernel=ckpt.with_name("upsample-interior.npz")
    result_dir=project/"CV_project/results"
    ref=json.loads((result_dir/"drct_polyphase_parity_cpu.json").read_text())
    if digest(ckpt)!=ref["checkpoint_sha256"] or digest(kernel)!=ref["coefficients_sha256"]:
        raise ValueError("Weight mismatch")
    model=install_polyphase_tail(load_model(DRCTLarge(fold_projections=True),ckpt),kernel)
    original=model.upsample.interior[0]
    weights=original.weight.asnumpy().reshape(3,4,4,64,5,5)[:,::-1,::-1,: ,::-1,::-1]
    bias=original.bias.asnumpy().reshape(3,4,4)[:,::-1,::-1]
    w=ms.Tensor(weights.copy().reshape(48,64,5,5))
    b=ms.Tensor(bias.copy().reshape(1,48,1,1))
    rows={}
    for k in ("0813","0885"):
        lr,hr=pair(project/"data/DIV2K",k,96)
        mask=ms.Tensor(shifted_mask(96,96))
        x=lr.transpose(2,0,1)[None].astype(np.float32)/255
        f=model.conv_before_upsample(body(model,x,mask,12))
        f1=model.conv_before_upsample(body(model,x[:,:,::-1,::-1],mask,12))
        a=model.upsample(f)+model.mean
        b1=ops.flip(model.upsample(f1)+model.mean,(2,3))
        aligned=ops.flip(f1,(2,3))
        naive=model.upsample(aligned)+model.mean
        rotated=ops.pixel_shuffle(ops.conv2d(aligned,w)+b,4)+model.mean
        reference=b1[:,:,8:-8,8:-8]
        merged=(a[:,:,8:-8,8:-8]+rotated)*.5
        expected=(a[:,:,8:-8,8:-8]+reference)*.5
        error=float(np.max(np.abs((merged-expected).asnumpy())))
        if error>1e-5:
            raise ValueError((k,error))
        target=hr[8:-8,8:-8]
        outputs={"single":a[:,:,8:-8,8:-8],"conjugated":merged,"full_two":expected,
                 "unadjusted":(a+naive)[:,:,8:-8,8:-8]*.5}
        rows[k]={"max_float_disagreement":error,
                 "scores":{arm:score(target,out.asnumpy()[0].transpose(1,2,0)) for arm,out in outputs.items()}}
    dump(result_dir/"drct_rotated_polyphase_check.json",
         {"rows":rows,"source_sha256":digest(Path(__file__)),"weights":ref["checkpoint_sha256"],
          "kernel":ref["coefficients_sha256"],"scope":"96 LR crops, polyphase interior; no learned parameters"})
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
