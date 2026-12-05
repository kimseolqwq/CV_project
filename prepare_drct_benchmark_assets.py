"""Build the frozen prior/ directory needed by the Ascend DRCT benchmark."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import mindspore as ms
import numpy as np

from drct_l import DRCTLarge
from fold_drct_projections import export
from probe_drct_fold_upsampler import coefficients
from region_pilot import digest, load_model


def verify(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 {actual}, expected {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="converted author EMA checkpoint")
    parser.add_argument("destination", type=Path, help="new prior directory")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("choose a new output directory")
    results = Path(__file__).resolve().parent / "results"
    fold_path = results / "drct_projection_fold_cpu.json"
    tail_path = results / "drct_upsample_fold_probe_cpu.json"
    fold = json.loads(fold_path.read_text())
    tail = json.loads(tail_path.read_text())
    verify(args.original, fold["original_sha256"])

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)
    with TemporaryDirectory(dir=args.destination.parent, prefix=".drct-assets-") as directory:
        staged = Path(directory) / "prior"
        kit = staged / "kit"
        kit.mkdir(parents=True)
        original = staged / "drct-l-ema.ckpt"
        folded = staged / "teacher-folded.ckpt"
        kernel = kit / "upsample-interior.npz"
        copyfile(args.original, original)
        export(original, folded)
        verify(folded, fold["folded_sha256"])
        model = load_model(DRCTLarge(fold_projections=True), folded)
        weight, bias = coefficients(model)
        np.savez(kernel, weight=weight, bias=bias)
        verify(kernel, tail["coefficients_sha256"])
        for path in (fold_path, tail_path):
            copyfile(path, kit / path.name)
        staged.rename(args.destination)
    print(f"Verified original checkpoint, folded checkpoint and kernel in {args.destination}")


if __name__ == "__main__":
    main()
