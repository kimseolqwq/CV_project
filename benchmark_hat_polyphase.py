"""Compare the official six-group HAT and its polyphase reconstruction on registered ×4 inputs."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import yaml

from probe_hat_complement import digest, score


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Reference digest mismatch: {path}")
    return path


def load_hat(ref):
    arch = checked(ref / "HAT/hat/archs/hat_arch.py",
                   "81d8cecf491975246c9ebb20480898c656f59de020f38b05daa68741e426117f")
    config = checked(ref / "HAT/options/test/HAT_SRx4_ImageNet-pretrain.yml",
                     "8cbf4b94aae73a44bfea598cd05f4122b7d216e189e832f3a6ff2432ca7c9786")
    weights = checked(ref / "HAT_SRx4_ImageNet-pretrain.pth",
                      "4ee053c42461187846dc0e93aa5abd34591c0725a8e044a59000e92ee215e833")
    code = arch.read_text().replace("from basicsr.utils.registry import ARCH_REGISTRY", "")
    code = code.replace("@ARCH_REGISTRY.register()", "").replace(
        "from basicsr.archs.arch_util import to_2tuple, trunc_normal_",
        "from torch.nn.modules.utils import _pair as to_2tuple\nfrom torch.nn.init import trunc_normal_")
    ns = {"__name__": "hat_reference"}
    exec(compile(code, str(arch), "exec"), ns)
    options = yaml.safe_load(config.read_text())
    args = options["network_g"].copy()
    model = ns[args.pop("type")](**args)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state[options["path"]["param_key_g"]], strict=True)
    return model.eval(), {p.name: digest(p) for p in (arch, config, weights)}


class PolyphaseTail(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        impulse_tail = deepcopy(original).double()
        zeros = torch.zeros(1, 64, 9, 9, dtype=torch.float64)
        constant = impulse_tail(zeros)
        impulses = zeros.repeat(64, 1, 1, 1)
        impulses[torch.arange(64), torch.arange(64), 4, 4] = 1
        responses = nn.functional.pixel_unshuffle(impulse_tail(impulses) - constant, 4)
        kernel = responses[:, :, 2:7, 2:7].flip((-2, -1)).permute(1, 0, 2, 3)
        conv = nn.Conv2d(64, 48, 5)
        conv.weight.copy_(kernel)
        conv.bias.copy_(nn.functional.pixel_unshuffle(constant, 4)[0, :, 4, 4])
        self.interior = nn.Sequential(conv, nn.PixelShuffle(4))

    def forward(self, x):
        h, w = x.shape[-2:]
        if min(h, w) <= 4 or 8*(h+w)*764928 + (h-4)*(w-4)*76800 >= h*w*764928:
            return self.original(x)
        top = self.original(x[:, :, :4, :])[:, :, :8, :]
        bottom = self.original(x[:, :, -4:, :])[:, :, -8:, :]
        left = self.original(x[:, :, :, :4])[:, :, 8:-8, :8]
        right = self.original(x[:, :, :, -4:])[:, :, 8:-8, -8:]
        return torch.cat((top, torch.cat((left, self.interior(x), right), dim=3), bottom), dim=2)


def profile(model):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
        model(torch.zeros(1, 3, 64, 64))
    costs = {e.key: e.flops // 2 for e in prof.key_averages()
             if e.key in {"aten::conv2d", "aten::mm", "aten::addmm", "aten::bmm"} and e.flops}
    assert {"aten::conv2d", "aten::bmm", "aten::addmm"} <= costs.keys()
    return {"mac": costs, "total_mac": sum(costs.values()), "parameters": sum(p.numel() for p in model.parameters())}


def inputs(project, split, results):
    data = project / "data"
    if split == "hold":
        ref = json.loads((results / "drct_hat_complement_cpu.json").read_text())
        protocol = checked(project / "runs/drct-relation-pair/protocol.json", ref["protocol"]["protocol_sha256"])
        protocol = json.loads(protocol.read_text())
        stream = project / "runs/drct-full64/stream"
        low, high = [np.load(checked(stream / k, protocol["stream_sha256"][k]), mmap_mode="r")
                     for k in ("lr.npy", "hr.npy")]
        for k in protocol["hold"]:
            i = protocol["steps"][k]
            yield k, low[i, 0].transpose(1, 2, 0), high[i, 0].transpose(1, 2, 0), 64, ref["rows"][k]["drct"]
    elif split == "valid":
        ref = json.loads((results / "drct_hat_div2k_valid_cpu.json").read_text())
        index = checked(project / "runs/drct-hr-context128/predictions.json", ref["spec"]["drct_index_sha256"])
        index = json.loads(index.read_text())
        for n in ref["spec"]["ids"]:
            k = f"{n:04d}"
            crop = index[k]["crop"]
            y, x = crop["lr_yx"]
            side = crop["lr_side"]
            pair = []
            for name, scale, path in [("lr", 1, f"DIV2K_valid_LR_bicubic/X4/{k}x4.png"),
                                      ("hr", 4, f"DIV2K_valid_HR/{k}.png")]:
                with Image.open(data / "DIV2K" / path) as im:
                    arr = np.array(im.crop((scale*x, scale*y, scale*(x+side), scale*(y+side))).convert("RGB"))
                if hashlib.sha256(arr).hexdigest() != crop[name+"_sha256"]:
                    raise ValueError(k)
                pair.append(arr)
            yield k, *pair, 64, ref["rows"][k]["folded_drct"]
    elif split == "set14":
        ref = json.loads((results / "drct_projection_fold_set14.json").read_text())
        for k, row in sorted(ref["rows"].items()):
            pair = []
            for kind in ("LR", "HR"):
                with Image.open(data / "Set14/image_SRF_4" / f"{k}_SRF_4_{kind}.png") as im:
                    pair.append(np.array(im.convert("RGB")))
            yield k, *pair, 0, row["original"]


@torch.inference_mode()
def main(project, splits):
    torch.set_num_threads(3)
    model, meta = load_hat(project / "references")
    results = project / "CV_project/results"
    out = results / "hat_standard_polyphase_cpu.json"
    cache = project / "runs/hat-standard-polyphase"
    cache.mkdir(parents=True, exist_ok=True)
    spec = {"artifacts": meta, "source_sha256": digest(Path(__file__)), "torch": str(torch.__version__),
            "refs": {k: digest(results / k) for k in ["drct_projection_fold_set14.json",
                     "drct_hat_complement_cpu.json", "drct_hat_div2k_valid_cpu.json"]}}
    record = json.loads(out.read_text()) if out.exists() else {"spec": spec, "rows": {}}
    if spec != record["spec"]:
        raise ValueError("Existing cache has different sources")
    record["standard"] = profile(model)
    tail = PolyphaseTail(nn.Sequential(model.upsample, model.conv_last))
    model.upsample, model.conv_last = tail, nn.Identity()
    record["polyphase"] = profile(model)
    captured = []
    hook = tail.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        for split in splits:
            rows = record["rows"].setdefault(split, {})
            for k, low, high, halo, reference in inputs(project, split, results):
                dest = cache / f"{split}-{k}.npz"
                if k in rows and dest.exists() and digest(dest) == rows[k]["prediction_sha256"]:
                    continue
                h, w = low.shape[:2]
                padded = np.pad(low, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="reflect")
                x = torch.from_numpy(padded.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255
                compact = model(x)[0, :, :4*h, :4*w].numpy().copy()
                feat, = captured
                captured.clear()
                orig = (tail.original(feat) / model.img_range + model.mean)[0, :, :4*h, :4*w].numpy().copy()
                delta = float(np.abs(orig - compact).max())
                q = [np.rint(np.clip(a, 0, 1)*255).astype(np.int16) for a in (orig, compact)]
                diff = np.abs(q[0] - q[1])
                if not np.isfinite(delta) or delta > 1e-5 or diff.max() > 1:
                    raise ValueError((split, k, delta, diff.max()))
                region = slice(halo, -halo or None)
                gt = Image.fromarray(high[region, region])
                a, b = [v[:, region, region] for v in (orig, compact)]
                np.savez(dest, standard=a, polyphase=b)
                rows[k] = {"drct": reference, "standard": score(gt, a), "polyphase": score(gt, b),
                           "max_float_error": delta, "changed_channels": int(np.count_nonzero(diff)),
                           "channels": diff.size, "max_uint8_error": int(diff.max()),
                           "input_sha256": hashlib.sha256(low.tobytes()).hexdigest(),
                           "hr_sha256": hashlib.sha256(high.tobytes()).hexdigest(),
                           "prediction_sha256": digest(dest)}
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(record, indent=2))
                tmp.replace(out)
                print(split, k, flush=True)
    finally:
        hook.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("splits", nargs="+", choices=["hold", "valid", "set14"])
    args = parser.parse_args()
    main(args.project, args.splits)
