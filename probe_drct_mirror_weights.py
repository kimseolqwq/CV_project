"""Check horizontal reflection in parameter space on fixed, window-aligned training crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_normalized_y import image
from region_pilot import digest, load_model


def mirror_parameters(model):
    edits = []
    length = 2 * WINDOW - 1
    for name, param in model.parameters_and_names():
        if name.endswith("relative_position_bias_table"):
            value = param.asnumpy().copy()
            mirror = value.reshape(length,length,-1)[:,::-1].reshape(value.shape)
        elif name.endswith(".weight") and len(param.shape) == 4:
            value = param.asnumpy().copy()
            mirror = value[...,::-1]
        elif name in ("upsample.0.bias","upsample.2.bias"):
            value = param.asnumpy().copy()
            mirror = value
        else:
            continue
        if name.startswith(("upsample.0.", "upsample.2.")):
            # PixelShuffle(2) channel order is C, vertical phase, horizontal phase.
            mirror = mirror.reshape((-1,2,2)+value.shape[1:])[:,:,::-1].reshape(value.shape)
        edits.append((param,value,np.ascontiguousarray(mirror)))
    if len(edits) != 68:
        raise ValueError(f"expected 60 position tables, six kernels and two phase biases; got {len(edits)}")
    return edits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("stream","folded","prior","output"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose an unused output")
    prior=json.loads(a.prior.read_text())
    if digest(a.folded)!=prior["folded_sha256"]:
        raise ValueError("checkpoint mismatch")
    for n,h in prior["stream_and_cache"]["stream_sha256"].items():
        if digest(a.stream/n)!=h:
            raise ValueError(n)
    low,high=[np.load(a.stream/f,mmap_mode="r")[:2].reshape(8,3,side,side) for f,side in
              (("lr.npy",32),("hr.npy",128))]
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=1)
    model=load_model(DRCTLarge(fold_projections=True),a.folded)
    edits=mirror_parameters(model)
    mask=ms.Tensor(shifted_mask(32,32))
    x=low.astype(np.float32)/255
    def run(images):
        return np.concatenate([model(ms.Tensor(np.ascontiguousarray(t[None])),mask).asnumpy() for t in images])
    base=run(x)
    direct=run(x[...,::-1])[...,::-1]
    for param,raw,mirror in edits:
        param.set_data(ms.Tensor(mirror))
    mirrored=run(x)
    err=np.abs(direct-mirrored)
    if err.max()>1e-5:
        raise ValueError(f"reflected checkpoint endpoint mismatch: {err.max()}")
    for param,raw,mirror in edits:
        param.set_data(ms.Tensor(0.5*(raw+mirror)))
    middle=run(x)
    ensemble=(base+direct)*0.5
    rows=[]
    for i in range(len(x)):
        gt=Image.fromarray(high[i].transpose(1,2,0))
        rows.append({label:list(map(float,metrics(gt,image(arr[i])))) for label,arr in
                     (("original",base),("mirror",mirrored),("output_mean",ensemble),("weight_mean",middle))})
    rec={"device":"CPU","mindspore":ms.__version__,"folded_sha256":digest(a.folded),
         "protocol":"first eight 32x32 LR training crops, horizontal reflection on window-aligned inputs",
         "source_ids":prior["fit_source_ids"][:8],"edited_tensors":len(edits),
         "endpoint_float_max":float(err.max()),"endpoint_float_mean":float(err.mean()),
         "midpoint_output_gap_rms":float(np.sqrt(np.mean((middle-ensemble)**2))),"rows":rows}
    save_record(a.output,rec)


if __name__=="__main__":
    main()
