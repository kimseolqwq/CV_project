"""Cross-check the first registered DRCT single/four-view pair using the released PyTorch network."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

from convert_drct_l import SOURCE_SHA256
from profile_drct_dataset_shapes import count
from select_drct_large_teacher import IDS, digest, dump, pair


@torch.inference_mode()
def main(project):
    from torchvision.transforms import functional
    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    torch.set_num_threads(2)
    ref = project/"references"
    ckpt = ref/"DRCT-L_X4.pth"
    if digest(ckpt) != SOURCE_SHA256:
        raise ValueError("Wrong release checkpoint")
    arch = ref/"DRCT/drct/archs/DRCT_arch.py"
    spec = importlib.util.spec_from_file_location("reference_drct", arch)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.DRCT(upscale=4, in_chans=3, img_size=64, window_size=16, gc=32,
                      img_range=1., depths=[6]*12, embed_dim=180, num_heads=[6]*12,
                      mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    net.load_state_dict(torch.load(ckpt,map_location="cpu",weights_only=True)["params_ema"],strict=True)
    net.eval()
    cache = project/"runs/drct-large-teacher-selection"
    protocol = json.loads((cache/"protocol.json").read_text())
    k = IDS[0]
    lr, _, info = pair(project,k)
    if info != protocol["inputs"][k]:
        raise ValueError(k)
    x = torch.from_numpy(lr.transpose(2,0,1).copy()[None]).float()/255
    predictions = [torch.flip(net(torch.flip(x,axes)),axes)[0].double() for axes in ((),(3,),(2,),(2,3))]
    output = {}
    for name, rgb in (("single",predictions[0]),("flip4",torch.stack(predictions).mean(0))):
        path = cache/f"{k}-{name}.npy"
        row = json.loads((cache/"drct.json").read_text())["rows"][k]
        if digest(path) != row[name]:
            raise ValueError(path)
        expected = rgb.permute(1,2,0).numpy()
        actual = np.load(path)
        error = np.abs(actual-expected)
        quant = [np.rint(np.clip(v,0,1)*255).astype(np.int16) for v in (actual,expected)]
        diff = np.abs(quant[0]-quant[1])
        output[name] = {"mean_absolute":float(error.mean()),"max_absolute":float(error.max()),
                        "max_uint8":int(diff.max()),"changed_channels":int(np.count_nonzero(diff)),"channels":diff.size}
        if error.max()>2e-5 or diff.max()>1:
            raise ValueError((name, output[name]))
    del net, predictions
    from probe_hat_complement import load_hat
    model, _ = load_hat(ref)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
        model(x)
    costs = {e.key:e.flops//2 for e in prof.key_averages()
             if e.key in {"aten::conv2d","aten::mm","aten::addmm","aten::bmm"} and e.flops}
    if not {"aten::conv2d","aten::addmm","aten::bmm"} <= set(costs):
        raise ValueError(costs)
    results = project/"CV_project/results"
    fold = json.loads((results/"drct_projection_fold_cpu.json").read_text())
    per_pixel = []
    for name in ("original_profile","folded_profile"):
        n,rem = divmod(fold[name]["total_mac"],64**2)
        assert rem == 0
        per_pixel.append(n)
    drct = count(128,128,*per_pixel)["polyphase_mac"]
    dump(results/"drct_large_teacher_probe.json",{"id":k,"image":info,"source_sha256":digest(Path(__file__)),
          "official_arch_sha256":digest(arch),"official_weight_sha256":digest(ckpt),"torch":str(torch.__version__),
          "protocol_sha256":digest(cache/"protocol.json"),"agreement":output,"hat_operator_macs":costs,
          "mac_128":{"single":drct,"flip4":4*drct,"hat_l":sum(costs.values())}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    main(p.parse_args().project)
