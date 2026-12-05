"""Derive the interior ×4 polyphase kernel of the frozen linear reconstruction tail."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from pilot_drct_head import save_record
from region_pilot import digest, load_model


def conv64(x, layer, bias):
    weights = layer.weight.asnumpy().astype(np.float64)
    pad = np.pad(x, ((0,0),(0,0),(1,1),(1,1)))
    windows = np.lib.stride_tricks.sliding_window_view(pad,(3,3),axis=(2,3))
    b, c, h, w = x.shape
    flat = windows.transpose(0,2,3,1,4,5).reshape(b*h*w, c*9)
    out = flat @ weights.reshape(len(weights),-1).T
    if bias:
        out += layer.bias.asnumpy()
    return out.reshape(b,h,w,-1).transpose(0,3,1,2)


def shuffle2(x):
    b,c,h,w = x.shape
    return x.reshape(b,c//4,2,2,h,w).transpose(0,1,4,2,5,3).reshape(b,c//4,2*h,2*w)


def coefficients(model):
    def tail(x, bias):
        for i in (0,2):
            x = shuffle2(conv64(x, model.upsample[i], bias))
        return conv64(x, model.conv_last, bias)
    weights = np.zeros((48,64,5,5),np.float64)
    for start in range(0,64,4):
        x = np.zeros((4,64,7,7),np.float64)
        x[np.arange(4),start+np.arange(4),3,3] = 1
        out = tail(x, False)
        for dy in range(-2,3):
            for dx in range(-2,3):
                y, z = 4*(3-dy), 4*(3-dx)
                weights[:,start:start+4,dy+2,dx+2] = out[:,:,y:y+4,z:z+4].reshape(4,48).T
    bias = tail(np.zeros((1,64,7,7),np.float64), True)[0,:,12:16,12:16].reshape(48)
    return weights.astype(np.float32), bias.astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("lr_images","checkpoint","profile","coefficients","output"):
        p.add_argument(k,type=Path)
    a = p.parse_args()
    if a.output.exists() or a.coefficients.exists():
        p.error("choose unused output paths")
    profile = json.loads(a.profile.read_text())
    if profile["folded_sha256"] != digest(a.checkpoint):
        raise ValueError("checkpoint differs from the verified fold")
    ms.set_context(mode=ms.PYNATIVE_MODE,device_target="CPU",runtime_num_threads=1)
    model = load_model(DRCTLarge(fold_projections=True),a.checkpoint)
    w,b = coefficients(model)
    compact = nn.SequentialCell(nn.Conv2d(64,48,5,pad_mode="pad",padding=2,has_bias=True,
                                          weight_init=ms.Tensor(w),bias_init=ms.Tensor(b)),nn.PixelShuffle(4))
    def old_tail(x):
        return model.conv_last(model.upsample(ms.Tensor(np.ascontiguousarray(x)))).asnumpy()
    rows = []
    for i,(h,width) in enumerate(((32,48),(48,32),(64,64)),start=1):
        path = a.lr_images/f"{i:04d}x4.png"
        with Image.open(path) as im:
            left,top=(im.width-width)//2,(im.height-h)//2
            rgb=np.asarray(im.convert("RGB").crop((left,top,left+width,top+h)))
        x=ms.Tensor(np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255)
        tapped=[]
        hook=model.conv_before_upsample.register_forward_hook(lambda _n,_i,out: tapped.append(out.asnumpy()))
        try:
            original=model(x,ms.Tensor(shifted_mask(h,width))).asnumpy()
        finally:
            hook.remove()
        (features,)=tapped
        raw=compact(ms.Tensor(features)).asnumpy()
        mean=model.mean.asnumpy()
        before=np.abs(raw+mean-original)
        # Two LR rows/columns of output need at most two more LR cells of context.
        raw[:,:,:8,:]=old_tail(features[:,:,:4,:])[:,:,:8,:]
        raw[:,:,-8:,:]=old_tail(features[:,:,-4:,:])[:,:,-8:,:]
        raw[:,:,:,:8]=old_tail(features[:,:,:,:4])[:,:,:,:8]
        raw[:,:,:,-8:]=old_tail(features[:,:,:,-4:])[:,:,:,-8:]
        reconstructed=raw+mean
        err=np.abs(reconstructed-original)
        q,pred=(np.rint(np.clip(arr,0,1)*255).astype(np.int16) for arr in (original,reconstructed))
        rows.append({"source":f"{i:04d}","lr_hw":[h,width],"lr_sha256":digest(path),
                     "unfixed_peak":float(before.max()),"interior_peak":float(before[:,:,8:-8,8:-8].max()),
                     "corrected_peak":float(err.max()),"corrected_mean":float(err.mean()),
                     "uint8_changed":int(np.count_nonzero(q!=pred)),"uint8_channels":int(q.size),
                     "uint8_max_error":int(np.abs(q-pred).max())})
    np.savez(a.coefficients,weight=w,bias=b)
    rec={"folded_sha256":digest(a.checkpoint),"coefficients_sha256":digest(a.coefficients),"rows":rows,
         "device":"CPU","mindspore":ms.__version__,"original_tail_mac_per_lr_cell":64*256*9*5+16*64*3*9,
         "collapsed_interior_mac_per_lr_cell":64*48*25,
         "strip_area_lr_cells":"8*(H+W), including repeated corners in the four strip calls"}
    save_record(a.output,rec)


if __name__=="__main__":
    main()
