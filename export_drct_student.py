"""Export a standalone, renumbered DRCT checkpoint after removing complete groups."""

import argparse
import tempfile
from pathlib import Path

import mindspore as ms

from drct_l import DRCTLarge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--drop", type=int, nargs="+", required=True, help="one-based original group numbers"
    )
    parser.add_argument(
        "--head",
        type=Path,
        help="optional head from pilot_drct_head.py at the same depth and group selection",
    )
    args = parser.parse_args()
    removed = set(args.drop)
    if len(removed) != len(args.drop) or not removed <= set(range(1, 13)) or len(removed) == 12:
        parser.error("specify distinct group numbers in 1..12, retaining at least one group")
    if args.output.exists() or args.output.suffix != ".ckpt":
        parser.error("use a new .ckpt output path")
    weights = ms.load_checkpoint(str(args.teacher))
    kept = [i for i in range(12) if i + 1 not in removed]
    student = DRCTLarge(groups=len(kept))
    if args.head:
        import json

        run = json.loads((args.head.parent / "result.json").read_text())
        from pilot_drct_head import DROPS

        if removed != {i + 1 for i in DROPS[run["depth"]]}:
            parser.error("the fitted head used a different set of removed groups")
        prefixes = {"pre": "conv_before_upsample", "up": "upsample", "out": "conv_last"}
        trained = ms.load_checkpoint(str(args.head))
        mapped = {}
        for name, value in trained.items():
            first, suffix = name.split(".", 1)
            mapped[prefixes[first] + "." + suffix] = value
        expected = {name for name in weights if name.split(".", 1)[0] in prefixes.values()}
        if expected != mapped.keys():
            raise ValueError("incomplete reconstruction head")
        weights.update(mapped)
    for name, target in student.parameters_and_names():
        original = name
        if name.startswith("layers."):
            _, index, suffix = name.split(".", 2)
            original = f"layers.{kept[int(index)]}.{suffix}"
        value = weights[original]
        if target.shape != value.shape or target.dtype != value.dtype:
            raise ValueError(f"tensor mismatch: {original}")
        target.set_data(value.data)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        partial = Path(tmp) / "student.ckpt"
        ms.save_checkpoint(student, str(partial))
        partial.rename(args.output)
    print(len(kept), sum(p.size for p in student.trainable_params()), args.output)


if __name__ == "__main__":
    main()
