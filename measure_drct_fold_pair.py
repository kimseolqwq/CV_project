"""Evaluate original and folded DRCT on one full image, optionally timing interleaved passes."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import mindspore as ms
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, predict_drct
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model
from train_div2k import load_pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("validation", "original", "folded", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--id", type=int, required=True, choices=range(801, 901))
    p.add_argument("--groups", type=int, default=12)
    p.add_argument("--device", choices=("Ascend", "CPU"), required=True)
    p.add_argument("--timed", action="store_true")
    p.add_argument("--local-view", action="store_true", help="apply the fixed texture-selected local view on the folded arm")
    p.add_argument("--polyphase", type=Path, help="also benchmark a folded model with the exported polyphase kernel")
    p.add_argument("--polyphase-probe", type=Path, help="verified kernel and folded checkpoint hashes")
    p.add_argument("--crop", type=int, help="optional square LR center crop for a local timing pilot")
    a = p.parse_args()
    if a.output.exists():
        p.error("use a new output")
    if bool(a.polyphase) != bool(a.polyphase_probe) or (a.polyphase and (a.local_view or a.groups != 12)):
        p.error("the polyphase comparison requires its probe and the ordinary 12-group folded baseline")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=a.device)
    if a.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    key = f"{a.id:04d}"
    lr, hr = load_pair(a.validation / "DIV2K_valid_LR_bicubic/X4" / f"{key}x4.png",
                       a.validation / "DIV2K_valid_HR" / f"{key}.png")
    if a.crop is not None:
        if not 1 <= a.crop <= min(lr.shape[:2]):
            p.error("invalid crop size")
        y, x = [(n - a.crop) // 2 for n in lr.shape[:2]]
        lr = lr[y:y+a.crop, x:x+a.crop]
        hr = hr[4*y:4*(y+a.crop), 4*x:4*(x+a.crop)]
    high = Image.fromarray(hr)
    models = {name: load_model(DRCTLarge(a.groups, fold_projections=name == "folded"), path)
              for name, path in (("original", a.original), ("folded", a.folded))}
    if a.polyphase:
        from drct_polyphase_tail import install_polyphase_tail
        probe = json.loads(a.polyphase_probe.read_text())
        if digest(a.folded) != probe["folded_sha256"] or digest(a.polyphase) != probe["coefficients_sha256"]:
            raise ValueError("kernel or folded checkpoint checksum mismatch")
        model = load_model(DRCTLarge(fold_projections=True), a.folded)
        models["polyphase"] = install_polyphase_tail(model, a.polyphase)
    predictors = {name: predict_drct for name in models}
    if a.local_view:
        from probe_drct_local_view import predict_local_view
        predictors["folded"] = predict_local_view
    names = list(models)
    warmups = 2 if a.timed else 0
    passes = 6 if a.timed else 1
    times = {name: [] for name in names}
    predictions = {}
    orders = list(permutations(names))
    for i in range(warmups + passes):
        for name in orders[i % len(orders)]:
            start = perf_counter()
            predictions[name] = predictors[name](models[name], lr)
            if a.device == "Ascend":
                ms.runtime.synchronize()
            if a.timed and i >= warmups:
                times[name].append(1000 * (perf_counter() - start))
    arrays = [np.asarray(predictions[x], dtype=np.int16) for x in names]
    err = np.abs(arrays[0] - arrays[1])
    record = {
        "id": key, "device": a.device, "mindspore": ms.__version__, "groups": a.groups,
        "lr_hw": list(lr.shape[:2]), "warmups": warmups, "passes": passes,
        "timed_scope": "batch-1 FP32 PyNative in-memory RGB input to quantized RGB host output, alternating order",
        "local_view": a.local_view, "times_ms": times, "uint8_channels": int(err.size), "changed_channels": int(np.count_nonzero(err)),
        "max_u8_error": int(err.max()), "original_sha256": digest(a.original), "folded_sha256": digest(a.folded),
        "scores": {name: [float(x) for x in metrics(high, pred)] for name, pred in predictions.items()},
    }
    if a.polyphase:
        delta = np.abs(arrays[1] - arrays[2])
        record.update(coefficients_sha256=digest(a.polyphase), crop_lr=a.crop,
                      execution_orders=[list(orders[i % len(orders)]) for i in range(warmups + passes)],
                      polyphase_changed_from_folded=int(np.count_nonzero(delta)),
                      polyphase_max_error_from_folded=int(delta.max()),
                      timed_scope="batch-1 FP32 PyNative in-memory RGB input to quantized RGB host output, all six arm orders")
    save_record(a.output, record)


if __name__ == "__main__":
    main()
