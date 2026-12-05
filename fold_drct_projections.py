"""Export DRCT by distributing each block's final linear projection over the residual sum."""

import argparse
from pathlib import Path

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge
from region_pilot import load_model


def export(source, destination, groups=12):
    if destination.exists():
        raise FileExistsError(destination)
    original = load_model(DRCTLarge(groups), source)
    folded = DRCTLarge(groups, fold_projections=True)
    values = original.parameters_dict()
    for i, layer in enumerate(original.layers):
        for j, adjust in enumerate(layer.adjust):
            prefix = f"layers.{i}.blocks.{j}."
            # With residual r and hidden activation h, A(r + Wh + b) + c
            # equals Ar + (AW)h + (Ab + c). Compose in float64, store in FP32.
            a = adjust.weight.asnumpy()[:, :, 0, 0].astype(np.float64)
            weights = values[prefix + "fc2.weight"].asnumpy()
            bias = values[prefix + "fc2.bias"].asnumpy()
            replacements = {
                "skip_projection.weight": a,
                "fc2.weight": a @ weights,
                "fc2.bias": a @ bias + adjust.bias.asnumpy(),
            }
            for name, array in replacements.items():
                key = prefix + name
                values[key] = ms.Parameter(ms.Tensor(array.astype(np.float32)), name=key)
            for suffix in ("weight", "bias"):
                del values[f"layers.{i}.adjust.{j}.{suffix}"]
    missing, extra = ms.load_param_into_net(folded, values, strict_load=True)
    if missing or extra:
        raise ValueError(f"folded checkpoint mismatch: {missing}, {extra}")
    ms.save_checkpoint(folded, str(destination))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--groups", type=int, default=12)
    args = parser.parse_args()
    export(args.source, args.destination, args.groups)
