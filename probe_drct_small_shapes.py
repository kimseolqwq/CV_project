"""Compare DRCT single-view implementations at small Ascend input sizes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import mindspore as ms
from PIL import Image

from drct_l import DRCTLarge, WINDOW
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fp16_dense import folded_fused, install_half_dense
from probe_drct_fused_attention import infer, prepare_masks
from region_pilot import digest, load_model
from train_div2k import load_pair


CASES = (("0811", 69, 69), ("0891", 69, 69), ("0811", 120, 80), ("0891", 80, 120),
         ("0811", 128, 128), ("0891", 128, 128), ("0811", 144, 180), ("0891", 144, 180))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new result path")
    kit = args.prior / "kit"
    raw = args.prior / "drct-l-ema.ckpt"
    folded = args.prior / "teacher-folded.ckpt"
    kernel = kit / "upsample-interior.npz"
    fold_info = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail_info = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    hashes = {path.name: digest(path) for path in (raw, folded, kernel)}
    if list(hashes.values()) != [fold_info["original_sha256"], fold_info["folded_sha256"],
                                 tail_info["coefficients_sha256"]]:
        raise ValueError("Frozen model artifact changed")

    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    original = load_model(DRCTLarge(), raw)
    explicit = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
    flash = folded_fused(folded, kernel)
    half = folded_fused(folded, kernel)
    install_half_dense(half)
    models = {"original": original, "folded_explicit": explicit, "fused": flash, "fused_fp16": half}
    for model in models.values():
        model.set_train(False)
    params = {name: sum(p.size for p in model.trainable_params()) for name, model in models.items()}
    arm_names = tuple(models)
    # Rotate all four starting points, then repeat with two reversed orders.
    timed_orders = tuple(arm_names[i:] + arm_names[:i] for i in range(len(arm_names)))
    timed_orders += (timed_orders[0][::-1], timed_orders[2][::-1])
    record = {"device": "Ascend", "mindspore": ms.__version__, "source_sha256": digest(Path(__file__)),
              "artifacts": hashes, "parameters": params, "rows": {}, "timed_orders": timed_orders}
    root = args.experiment / "val"
    plan = json.loads((args.experiment / "images.json").read_text())
    inputs = {}
    for source in dict.fromkeys(case[0] for case in CASES):
        low, high = load_pair(root / f"DIV2K_valid_LR_bicubic/X4/{source}x4.png",
                              root / f"DIV2K_valid_HR/{source}.png")
        for kind, pixels in (("lr", low), ("hr", high)):
            if sha256(pixels.tobytes()).hexdigest() != plan[source][kind]:
                raise ValueError(f"Input hash changed for {source} {kind}")
        inputs[source] = (low, high)

    for source, height, width in CASES:
        all_low, all_high = inputs[source]
        y, x = (all_low.shape[0] - height) // 2, (all_low.shape[1] - width) // 2
        low = all_low[y:y+height, x:x+width]
        high = Image.fromarray(all_high[4*y:4*(y+height), 4*x:4*(x+width)])
        padded = tuple(size + (-size) % WINDOW for size in (height, width))
        masks = prepare_masks(padded)

        def predict(name):
            return infer(models[name], low, masks, fused=name.startswith("fused"))

        scores = {name: list(map(float, metrics(high, Image.fromarray(predict(name)))))
                  for name in models}
        timings = {name: [] for name in models}
        warmups = (arm_names, arm_names[::-1])
        for i, order in enumerate(warmups + timed_orders):
            for name in order:
                ms.runtime.synchronize()
                start = perf_counter()
                predict(name)
                ms.runtime.synchronize()
                if i >= len(warmups):
                    timings[name].append(1000 * (perf_counter() - start))
        key = f"{source}-{height}x{width}"
        record["rows"][key] = {
            "lr_hw": [height, width], "padded_lr_hw": list(padded), "scores": scores,
            "lr_sha256": sha256(low.tobytes()).hexdigest(),
            "hr_sha256": sha256(high.tobytes()).hexdigest(),
            "times_ms": timings, "median_ms": {name: median(values) for name, values in timings.items()},
        }
        save_record(args.output, record)
        print(key, record["rows"][key]["median_ms"], flush=True)
    print("DRCT_SMALL_SHAPES_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
