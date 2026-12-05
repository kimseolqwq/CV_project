"""Export the pinned official Torch RLFN and verify normalized outputs before saving a MindSpore checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

SOURCE = "3c9be7b9d7a4bece9b68c83a56a1ffb38010f76413d5f215be6b4be842e18fb2"
REVISION = "bccfde91bf8b2de80789ec033a029e6f2a932330"


def export(root, output):
    import torch
    sys.path.insert(0, str(root.resolve()))
    from model.rlfn_ntire import RLFN_Prune

    path = root/"model_zoo/rlfn_ntire_x4.pth"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected upstream weights")
    import subprocess
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != REVISION:
        raise ValueError("Unexpected upstream source revision")
    subprocess.run(["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--", "model"], check=True)
    net = RLFN_Prune().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    arrays = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    rng = np.random.default_rng(13)
    with torch.inference_mode():
        for i, shape in enumerate([(1, 3, 64, 64), (1, 3, 35, 53)]):
            probe = rng.random(shape, dtype=np.float32)
            arrays[f"input_{i}"] = probe
            arrays[f"output_{i}"] = (net(torch.from_numpy(probe)*255)/255).numpy()
    arrays["source_sha256"] = np.array(SOURCE)
    with output.open("xb") as f:
        np.savez(f, **arrays)


def convert(source, dest):
    import mindspore as ms
    from rlfn_ntire import RLFNNTIRE

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    net = RLFNNTIRE()
    net.set_train(False)
    probes = []
    with np.load(source, allow_pickle=False) as data:
        expected = set(net.parameters_dict()) | {"input_0", "output_0", "input_1", "output_1", "source_sha256"}
        if set(data.files) != expected or data["source_sha256"].item() != SOURCE:
            raise ValueError("Unexpected state dictionary")
        for name, param in net.parameters_and_names():
            a = data[name]
            if a.shape != param.shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid parameter {name}")
            param.set_data(ms.Tensor(a))
        for i in range(2):
            x, ref = data[f"input_{i}"], data[f"output_{i}"]
            actual = net(ms.Tensor(x)).asnumpy()
            np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=2e-5)
            diff = np.abs(actual-ref)
            probes.append({"shape": list(x.shape), "max_abs": float(diff.max()), "mean_abs": float(diff.mean())})
    with TemporaryDirectory(dir=dest.parent) as temp:
        work = Path(temp)/"rlfn"
        work.mkdir()
        ckpt = work/"rlfn-ntire.ckpt"
        ms.save_checkpoint(net, str(ckpt))
        record = {"upstream_revision": REVISION, "source_sha256": SOURCE, "mindspore": ms.__version__,
                  "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                  "parameters": sum(x.size for x in net.trainable_params()),
                  "tensors": len(net.trainable_params()), "probes": probes}
        (work/"parity.json").write_text(json.dumps(record, indent=2)+"\n")
        work.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "convert"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "export":
        export(args.source, args.output)
    else:
        convert(args.source, args.output)


if __name__ == "__main__":
    main()
