"""Measure fixed two-, four- and eight-view teacher targets on the locked DIV2K images."""
import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import load_model


def predict_float(net, image):
    h,w=image.shape[:2]
    pad=reflect_pad_rgb(image)
    x=np.ascontiguousarray(pad.transpose(2,0,1)[None],dtype=np.float32)/255
    mask=ms.Tensor(shifted_mask(*pad.shape[:2]))
    return net(ms.Tensor(x),mask).asnumpy()[0,:,:4*h,:4*w].transpose(1,2,0)


def transform(image, transpose, flip_y, flip_x, inverse=False):
    if transpose and not inverse:
        image=image.swapaxes(0,1)
    if flip_y:
        image=image[::-1]
    if flip_x:
        image=image[:,::-1]
    if transpose and inverse:
        image=image.swapaxes(0,1)
    return image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("teacher",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",choices=["CPU","Ascend"],required=True)
    a=p.parse_args()
    if a.output.exists(): p.error("use a new output file")
    ms.set_context(device_target=a.device, mode=ms.PYNATIVE_MODE)
    net=load_model(DRCTLarge(),a.teacher)
    ids=(823,814,837,850,864,885,897,848)
    result={"device":a.device,"mindspore":ms.__version__,"ids":ids,"rows":{}}
    for n in ids:
        key=f"{n:04d}"
        with Image.open(a.data/"DIV2K_valid_LR_bicubic"/"X4"/f"{key}x4.png") as im:
            low=np.array(im.convert("RGB"))
        h,w=low.shape[:2]
        with Image.open(a.data/"DIV2K_valid_HR"/f"{key}.png") as im:
            high=im.crop((0,0,4*w,4*h)).convert("RGB")
        summed=np.zeros((4*h,4*w,3),np.float32)
        count=0
        row={}
        for transpose in (False,True):
            for fy,fx in ((False,False),(True,True),(False,True),(True,False)):
                view=transform(low,transpose,fy,fx)
                pred=transform(predict_float(net,view),transpose,fy,fx,inverse=True)
                if not np.isfinite(pred).all(): raise ValueError(key)
                summed+=pred
                count+=1
                if count in (1,2,4,8):
                    rgb=Image.fromarray(np.rint(np.clip(summed/count,0,1)*255).astype(np.uint8))
                    row[str(count)]=[float(v) for v in metrics(high,rgb)]
        result["rows"][key]=row
        save_record(a.output,result)
        print("IMAGE",key,row,flush=True)
    print("COMPLETE",flush=True)

if __name__=="__main__":
    main()
