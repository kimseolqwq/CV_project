"""Count multiply-accumulates from executed FP32 DRCT layer shapes at each depth."""

import argparse
import json
from collections import Counter
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import nn

from drct_l import DEFAULT_MLP_WIDTHS, DRCTLarge, WindowAttention, shifted_mask


def profile(groups, side, mlp_widths=DEFAULT_MLP_WIDTHS, fold_projections=False, model=None):
    if model is None:
        model = DRCTLarge(groups, mlp_widths=mlp_widths, fold_projections=fold_projections)
    model.set_train(False)
    counts = Counter()
    calls = Counter()
    handles = []

    def record(cell):
        def hook(_name, inputs, output):
            if isinstance(cell, nn.Conv2d):
                kind = "convolution"
                mac = int(output.size * np.prod(cell.weight.shape[1:]))
            elif isinstance(cell, nn.Dense):
                kind = "linear"
                mac = output.size * cell.weight.shape[1]
            else:
                kind = "attention_qk_and_av"
                windows, tokens, width = inputs[0].shape
                mac = 2 * windows * tokens * tokens * width
            counts[kind] += int(mac)
            calls[kind] += 1

        return hook

    for _, cell in model.cells_and_names():
        if isinstance(cell, (nn.Conv2d, nn.Dense, WindowAttention)):
            handles.append(cell.register_forward_hook(record(cell)))
    try:
        low = ms.Tensor(np.zeros((1, 3, side, side), dtype=np.float32))
        out = model(low, ms.Tensor(shifted_mask(side, side))).asnumpy()
    finally:
        for handle in handles:
            handle.remove()
    if calls["attention_qk_and_av"] != 5 * groups or out.shape != (1, 3, 4 * side, 4 * side):
        raise RuntimeError("incomplete execution")
    return {
        "parameters": sum(p.size for p in model.trainable_params()),
        "mac": dict(counts),
        "calls": dict(calls),
        "total_mac": sum(counts.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
    result = {
        "lr_bchw": [1, 3, 64, 64],
        "mindspore": ms.__version__,
        "definition": "one multiply and accumulation = one MAC; convolution, linear, QK and AV only; excludes bias, norm, activation, softmax, indexing and data movement",
        "depths": {k: profile(k, 64) for k in (12, 11, 10)},
    }
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
