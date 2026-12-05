"""Mix two window placements after the first residual group, then decode once."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, IDS
from probe_drct_suffix_ensemble import canvases, model_input, tail
from region_pilot import digest, load_model
from train_div2k import load_pair


CROP_IDS = ("0813", "0837", "0861", "0885")


def predict(model, low, fused, verify=False):
    end, start, top, left = canvases(low)
    h, w = low.shape[:2]
    additive = shifted_mask(*end.shape[:2])
    mask = ms.Tensor(additive[:, None] < 0 if fused else additive)
    initial = model.layers[0]

    def first(canvas):
        pixels = model_input(canvas)
        shallow = model.conv_first(pixels - model.mean)
        source = model.patch_norm(shallow.transpose(0, 2, 3, 1))
        return shallow, initial(source, model.indices, mask)

    shallow, base_features = first(end)
    _, alternate_features = first(start)
    base_visible = base_features[:, :h, :w]
    alternate_visible = alternate_features[:, top:top+h, left:left+w]
    mixed = (base_visible + alternate_visible) * 0.5
    # The reflected margin remains in the base coordinate frame.
    if left:
        mixed = ops.concat((mixed, base_features[:, :h, w:]), axis=2)
    if top:
        mixed = ops.concat((mixed, base_features[:, h:]), axis=1)

    def finish(features):
        for layer in model.layers[1:]:
            features = layer(features, model.indices, mask)
        return tail(model, features, shallow)[0, :, :4*h, :4*w].asnumpy().transpose(1, 2, 0)

    base = finish(base_features)
    candidate = finish(mixed)
    if verify:
        direct = model(model_input(end), mask)[0, :, :4*h, :4*w].asnumpy().transpose(1, 2, 0)
        np.testing.assert_allclose(base, direct, rtol=0, atol=1e-6)
    if not (top or left):
        np.testing.assert_array_equal(base, candidate)
    return base, candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "kernel", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", choices=("CPU", "Ascend"), required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use an unused output path")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target=args.device)
    if args.device == "CPU":
        ms.set_context(runtime_num_threads=3)
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), args.checkpoint), args.kernel)
    fused = args.device == "Ascend"
    if fused:
        for layer in model.layers:
            for block in layer.blocks:
                block.attn = FusedWindowAttention(block.attn)
    model.set_train(False)
    keys = IDS if fused else CROP_IDS
    expected = json.loads(Path("suffix-ensemble-plan.json").read_text())["rows"] if fused else {}
    params = sum(p.size for p in model.trainable_params())
    rec = {"code_sha256": digest(Path(__file__)), "device": args.device, "mindspore": ms.__version__,
           "weights": {p.name: digest(p) for p in (args.checkpoint, args.kernel)},
           "parameters": params, "extra_training_steps": 0, "ids": list(keys), "rows": {}}
    for key in keys:
        low, high = load_pair(args.data / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                              args.data / f"DIV2K_valid_HR/{key}.png")
        if not fused:
            h, w = 95, 93
            y, x = (low.shape[0] - h) // 2, (low.shape[1] - w) // 2
            low, high = low[y:y+h, x:x+w], high[4*y:4*(y+h), 4*x:4*(x+w)]
        pixel_hashes = {k: sha256(v.tobytes()).hexdigest()
                        for k, v in (("lr", low), ("hr", high))}
        if fused and pixel_hashes != expected[key]["pixel_sha256"]:
            raise ValueError(f"Unexpected image {key}")
        base, candidate = predict(model, low, fused, verify=(key == keys[0]))
        def score(pixels):
            return list(map(float, metrics(Image.fromarray(high), Image.fromarray(
                np.rint(255 * np.clip(pixels, 0, 1)).astype(np.uint8)))))
        scores = np.asarray([score(base), score(candidate)])
        rec["rows"][key] = {"lr_hw": list(low.shape[:2]), "pixel_sha256": pixel_hashes,
                            "base": scores[0].tolist(), "mixed": scores[1].tolist(),
                            "delta": (scores[1] - scores[0]).tolist()}
        save_record(args.output, rec)
        print(key, rec["rows"][key]["delta"], flush=True)
    delta = np.array([row["delta"] for row in rec["rows"].values()])
    rec["summary"] = {"mean_delta": delta.mean(0).tolist(), "wins": int((delta[:, 0] > 0).sum())}
    save_record(args.output, rec)
    print("FIRST_GROUP_PHASE_COMPLETE", rec["summary"], digest(args.output), flush=True)


if __name__ == "__main__":
    main()
