"""Compare two initializations of a compact group replacement under identical HR supervision."""
import argparse
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops
from PIL import Image

from drct_l import DRCTLarge, predict_drct, shifted_mask
from evaluate_set14 import metrics
from fit_drct_group_adapter import Adapter, prefix
from pilot_drct_head import save_record
from region_pilot import load_model


class Student(nn.Cell):
    def __init__(self, teacher, adapter):
        super().__init__()
        self.teacher = teacher
        self.adapter = adapter

    def construct(self, pixels, mask):
        t = self.teacher
        shallow, x = prefix(t, pixels, mask)
        if self.adapter is not None:
            x = x + self.adapter(x)
        for i in range(4, 12):
            x = t.layers[i](x, t.indices, mask)
        body = t.conv_after_body(t.norm(x).transpose(0, 3, 1, 2)) + shallow
        return t.conv_last(t.upsample(t.conv_before_upsample(body))) + t.mean


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("feature_adapter", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", choices=["CPU","Ascend"], required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    teacher=load_model(DRCTLarge(), a.kit/"teacher.ckpt")
    for param in teacher.get_parameters(): param.requires_grad=False
    inputs, targets = [np.load(a.kit/"stream"/file, mmap_mode="r",allow_pickle=False)
                       for file in ("lr.npy","hr.npy")]
    mask=ms.Tensor(shifted_mask(32,32))
    students={"skip":Student(teacher,None)}
    ids=[823,814,837,850,864,885,897,848]
    record={"device":a.device,"mindspore":ms.__version__,"steps":64,"batch":4,"learning_rate":0.0003,
            "loss":"RGB L1 excluding 4 HR border pixels","ids":ids,"training":{},"images":{}}
    for arm in ("hr","feature_hr"):
        ms.set_seed(23)
        adapter=Adapter()
        if arm=="feature_hr":
            adapter=load_model(adapter,a.feature_adapter)
        model=Student(teacher,adapter)
        optimizer=nn.Adam(adapter.trainable_params(), learning_rate=0.0003)
        def objective(low, high):
            return ops.mean(ops.abs(model(low,mask)[:,:,4:-4,4:-4]-high[:,:,4:-4,4:-4]))
        gradient=ms.value_and_grad(objective,None,optimizer.parameters)
        losses=[]
        for step in range(64):
            low=ms.Tensor(inputs[step].astype(np.float32)/255)
            high=ms.Tensor(targets[step].astype(np.float32)/255)
            loss,grads=gradient(low,high)
            optimizer(grads)
            value=float(loss.asnumpy())
            if not np.isfinite(value): raise ValueError(f"nonfinite loss at step {step+1}")
            losses.append(value)
            if step in (0,7,31,63): print("TRAIN",arm,step+1,value,flush=True)
        ms.save_checkpoint(adapter,str(a.output/f"{arm}.ckpt"))
        record["training"][arm]=losses
        save_record(a.output/"result.json",record)
        model.set_train(False)
        students[arm]=model

    for n in ids:
        key=f"{n:04d}"
        with Image.open(a.data/"DIV2K_valid_LR_bicubic"/"X4"/f"{key}x4.png") as source:
            low=np.array(source.convert("RGB"))
        h,w=low.shape[:2]
        with Image.open(a.data/"DIV2K_valid_HR"/f"{key}.png") as source:
            high=source.crop((0,0,4*w,4*h)).convert("RGB")
        record["images"][key]={}
        for arm,model in students.items():
            pred=predict_drct(model,low)
            record["images"][key][arm]=[float(z) for z in metrics(high,pred)]
            save_record(a.output/"result.json",record)
            print("IMAGE",key,arm,record["images"][key][arm],flush=True)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
