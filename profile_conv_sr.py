"""Count convolution multiply-accumulates from observed shapes on one 64x64 LR input."""
import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np

from rlfn_ntire import RLFNNTIRE
from sr_model import CompactSR


def count(model, side=64):
    rows = []
    handles = []

    def record(name, cell):
        def hook(_cell_id, _args, output):
            batch, channels, height, width = output.shape
            kernel = cell.weight.shape
            rows.append({"layer": name, "output": list(output.shape), "kernel": list(kernel),
                         "mac": int(batch * channels * height * width * np.prod(kernel[1:]))})
        return hook

    for name, cell in model.cells_and_names():
        if isinstance(cell, nn.Conv2d):
            handles.append(cell.register_forward_hook(record(name, cell)))
    model.set_train(False)
    try:
        result = model(ms.Tensor(np.zeros((1, 3, side, side), dtype=np.float32))).asnumpy()
    finally:
        for h in handles:
            h.remove()
    if result.shape != (1, 3, 4 * side, 4 * side) or not rows:
        raise ValueError("Unexpected forward graph")
    return {"parameters": sum(p.size for p in model.trainable_params()), "conv_mac": sum(r["mac"] for r in rows),
            "convolutions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    data = {"definition": "One kernel coefficient times one input accumulated for one output counts as one MAC. "
                          "Includes convolutions only. Bias, interpolation, pooling, nonlinearities and data movement excluded.",
            "lr_shape": [1, 3, 64, 64], "compact": count(CompactSR()), "rlfn": count(RLFNNTIRE())}
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(data["compact"]["conv_mac"], data["rlfn"]["conv_mac"])


if __name__ == "__main__":
    main()
