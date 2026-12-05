"""Score a saved compact-model checkpoint on complete DIV2K validation images."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mindspore as ms

from sr_model import MODELS
from train_div2k import pairs, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=MODELS, default="baseline")
    parser.add_argument("--device", choices=["CPU", "Ascend"], default="CPU")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output file")
    files = pairs(args.data, "valid")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    model = MODELS[args.model]()
    missing, extra = ms.load_param_into_net(model, ms.load_checkpoint(str(args.checkpoint)), strict_load=True)
    if missing or extra:
        raise ValueError(f"Checkpoint mismatch: {missing}, {extra}")
    model.set_train(False)
    with args.checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = {"checkpoint_sha256": digest, "device": args.device, "mindspore": ms.__version__,
              "model": args.model, "validation": validate(model, files)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        tmp = Path(directory) / "result.json"
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.rename(args.output)
    print(result["validation"]["mean"], flush=True)


if __name__ == "__main__":
    main()
