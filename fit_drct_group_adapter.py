"""Screen a narrow spatial residual adapter replacing DRCT-L group four on paired crops."""
import argparse
import json
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn, ops

from drct_group_adapter import Adapter
from drct_l import DRCTLarge, shifted_mask
from finetune_drct import CONFIRM, FIVE_POSITIONS
from pilot_drct_head import SIDE, crop, score, save_record
from region_pilot import load_model


def prefix(net, pixels, mask):
    shallow = net.conv_first(pixels - net.mean)
    x = net.patch_norm(shallow.transpose(0, 2, 3, 1))
    for i in range(3):
        x = net.layers[i](x, net.indices, mask)
    return shallow, x


def finish(net, shallow, x, mask):
    for i in range(4, 12):
        x = net.layers[i](x, net.indices, mask)
    body = net.conv_after_body(net.norm(x).transpose(0, 3, 1, 2)) + shallow
    return (net.conv_last(net.upsample(net.conv_before_upsample(body))) + net.mean).asnumpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["CPU","Ascend"], required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    ms.set_context(device_target=args.device, mode=ms.PYNATIVE_MODE)
    ms.set_seed(23)
    teacher = load_model(DRCTLarge(), args.kit/"teacher.ckpt")
    adapter = Adapter()
    stream = np.load(args.kit/"stream/lr.npy", mmap_mode="r", allow_pickle=False)
    mask = ms.Tensor(shifted_mask(32, 32))
    inputs, targets = [], []
    for batch in stream[:20]:
        _, x = prefix(teacher, ms.Tensor(batch.astype(np.float32)/255), mask)
        inputs.append(x.asnumpy())
        targets.append((teacher.layers[3](x, teacher.indices, mask)-x).asnumpy())
    x = np.concatenate(inputs)
    target = np.concatenate(targets)
    assert x.shape == target.shape == (80, 32, 32, 180)
    norm = float(np.mean(target[:64]**2))
    optimizer = nn.Adam(adapter.trainable_params(), learning_rate=0.001)
    def loss_fn(a, b):
        return ops.mean((adapter(a)-b)**2)/norm
    gradient = ms.value_and_grad(loss_fn, None, optimizer.parameters)
    rng = np.random.default_rng(23)
    losses = []
    for step in range(320):
        idx = rng.choice(64, 4, replace=False)
        loss, grads = gradient(ms.Tensor(x[idx]), ms.Tensor(target[idx]))
        optimizer(grads)
        losses.append(float(loss.asnumpy()))
        if step in (0, 79, 159, 319):
            print("TRAIN", args.device, step+1, losses[-1], flush=True)
    assert np.isfinite(losses).all()
    adapter.set_train(False)
    ms.save_checkpoint(adapter, str(args.out/"adapter.ckpt"))
    residual_error = np.concatenate([adapter(ms.Tensor(a)).asnumpy() for a in np.split(x[64:],4)])-target[64:]
    record = dict(device=args.device, mindspore=ms.__version__, seed=23, steps=len(losses), loss=losses,
                  parameters=sum(p.size for p in adapter.trainable_params()), fit_crops=64,
                  heldout_crops=16, heldout_relative_mse=float(np.mean(residual_error**2)/np.mean(target[64:]**2)),
                  ids=CONFIRM, positions=FIVE_POSITIONS, rows={})
    save_record(args.out/"result.json", record)
    valmask = ms.Tensor(shifted_mask(SIDE,SIDE))
    for n in CONFIRM:
        samples = []
        for pos in FIVE_POSITIONS:
            root=args.kit/"stream/data"
            if pos != (2,2): root=root/f"position-{pos[0]}-{pos[1]}"
            low, high = crop(root, "valid", n, pos)
            shallow, z = prefix(teacher, ms.Tensor(np.ascontiguousarray(low)), valmask)
            preds = {"teacher":teacher.layers[3](z,teacher.indices,valmask),"skip":z,"adapter":z+adapter(z)}
            samples.append({k:score(high,finish(teacher,shallow,v,valmask)) for k,v in preds.items()})
        record["rows"][n]=samples
        save_record(args.out/"result.json", record)
        print("validation",n,flush=True)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()
