"""Average floating-point weights from checkpoints along one optimization trajectory."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mindspore as ms
import numpy as np


def average(paths, destination):
    sums = {}
    for index, path in enumerate(paths):
        state = ms.load_checkpoint(str(path))
        if index and set(state) != set(sums):
            raise ValueError(f"Parameter names differ in {path}")
        for name, parameter in state.items():
            array = parameter.asnumpy()
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Expected finite float32 weights for {name} in {path}")
            if not index:
                sums[name] = array.astype(np.float64)
            elif array.shape != sums[name].shape:
                raise ValueError(f"Parameter shape differs for {name} in {path}")
            else:
                sums[name] += array
    params = [{"name": key, "data": ms.Tensor((value / len(paths)).astype(np.float32))}
              for key, value in sums.items()]
    ms.save_checkpoint(params, str(destination))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    paths = [path.resolve() for path in args.inputs]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        parser.error("Provide at least two distinct input checkpoints")
    if args.output.exists() or args.output.suffix != ".ckpt":
        parser.error("Expected a new .ckpt output")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as stage:
        tmp = Path(stage) / args.output.name
        average(paths, tmp)
        tmp.rename(args.output)


if __name__ == "__main__":
    main()
