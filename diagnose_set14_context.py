"""Disentangle center selection from input context for the two frozen Set14 reference models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate_set14 import metrics


def predictor(project, arm):
    if arm == "drct":
        import mindspore as ms
        from drct_l import DRCTLarge, predict_drct
        from region_pilot import load_model
        ckpt = project / "references/drct-l-ema.ckpt"
        reference = json.loads((project / "CV_project/results/drct_projection_fold_set14.json").read_text())
        if hashlib.sha256(ckpt.read_bytes()).hexdigest() != reference["original_sha256"]:
            raise ValueError("DRCT weight mismatch")
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU", runtime_num_threads=3)
        net = load_model(DRCTLarge(), ckpt)
        return lambda lr: predict_drct(net, lr)
    import torch
    from benchmark_hat_polyphase import load_hat
    torch.set_num_threads(3)
    net, _ = load_hat(project / "references")

    @torch.no_grad()
    def predict(lr):
        x = torch.from_numpy(lr.transpose(2, 0, 1).copy()[None]).float() / 255
        rgb = net(x)[0].permute(1, 2, 0).numpy()
        return Image.fromarray(np.rint(255*np.clip(rgb, 0, 1)).astype(np.uint8))
    return predict


def main(project, arm):
    results = project / "CV_project/results"
    ref = results / "hat_standard_set14_cpu.json"
    reference = json.loads(ref.read_text())["rows"]
    if len(reference) != 14:
        raise ValueError("Incomplete full-image benchmark")
    cache = project / "runs/set14-context-centers"
    cache.mkdir(parents=True, exist_ok=True)
    predict = predictor(project, arm)
    rows = {}
    for key, full in reference.items():
        folder = "drct-l-ema/set14-x4" if arm == "drct" else "hat-standard-set14"
        full_path = project / "runs" / folder / f"{key}_SRF_4_SR.png"
        data = project / "data/Set14/image_SRF_4"
        with Image.open(data / f"{key}_SRF_4_HR.png") as high, Image.open(full_path) as whole:
            gt, orig = high.convert("RGB"), whole.convert("RGB")
        with Image.open(data / f"{key}_SRF_4_LR.png") as image:
            lr = np.array(image.convert("RGB"))
        h, w = lr.shape[:2]
        padded = np.pad(lr, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="reflect")
        y, x = [16*((n-64)//32) for n in padded.shape[:2]]
        if min(y, x) < 0 or y+48 > h or x+48 > w:
            raise ValueError("Selected HR pixels outside real image")
        tile = predict(padded[y:y+64, x:x+64])
        box = (4*x+64, 4*y+64, 4*x+192, 4*y+192)
        same_gt = gt.crop(box)
        local = tile.crop((64, 64, 192, 192))
        dest = cache / f"{arm}-{key}.png"
        local.save(dest)
        remeasured = list(map(float, metrics(gt, orig)))
        np.testing.assert_allclose(remeasured, full[arm], atol=1e-11, rtol=0)
        rows[key] = {"lr_xy": [x, y], "full": remeasured,
                     "center_from_full": list(map(float, metrics(same_gt, orig.crop(box)))),
                     "center_from_crop": list(map(float, metrics(same_gt, local))),
                     "prediction_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    result = {"model": arm, "rows": rows, "reference_sha256": hashlib.sha256(ref.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    output = results / f"set14_context_{arm}.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("arm", choices=["standard", "drct"])
    a = parser.parse_args()
    main(a.project, a.arm)
