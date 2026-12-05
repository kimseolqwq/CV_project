"""Separate padding phase, true rotation, and phase-correct DRCT suffix replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mindspore as ms
from mindspore import ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import FusedWindowAttention, IDS
from region_pilot import digest, load_model
from train_div2k import load_pair


Y = np.array([65.481, 128.553, 24.966], dtype=np.float32) / 255
CONFIRM_IDS = ("0804", "0816", "0828", "0840", "0852", "0876", "0888", "0900")


def canvases(low):
    end = reflect_pad_rgb(low)
    start = reflect_pad_rgb(low[::-1, ::-1])[::-1, ::-1]
    h, w = low.shape[:2]
    top, left = end.shape[0] - h, end.shape[1] - w
    if not np.array_equal(end[:h, :w], low) or not np.array_equal(start[top:, left:], low):
        raise ValueError("Padded canvases changed the raw image")
    return end, start, top, left


def model_input(rgb):
    pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    return ms.Tensor(pixels / 255)


def prefix(model, shallow, mask):
    features = model.patch_norm(shallow.transpose(0, 2, 3, 1))
    for i in range(11):
        features = model.layers[i](features, model.indices, mask)
    return features


def tail(model, features, shallow):
    body = model.conv_after_body(model.norm(features).transpose(0, 3, 1, 2)) + shallow
    return model.upsample(model.conv_before_upsample(body)) + model.mean


def variants(model, low, check=False):
    end, start, top, left = canvases(low)
    h, w = low.shape[:2]
    mask = ms.Tensor(shifted_mask(*end.shape[:2])[:, None] < 0)
    last = model.layers[11]

    def decode(feature, shallow, run_group=True):
        output = last(feature, model.indices, mask) if run_group else feature
        return tail(model, output, shallow)

    def extract(padded):
        return model.conv_first(model_input(padded) - model.mean)

    def host(output, y=0, x=0, rotated=False):
        if rotated:
            output = ops.reverse(output, (2, 3))
        cropped = output[0, :, 4*y:4*(y+h), 4*x:4*(x+w)].asnumpy().transpose(1, 2, 0)
        if not np.isfinite(cropped).all():
            raise ValueError("Nonfinite reconstruction")
        return cropped

    shallow = extract(end)
    feature = prefix(model, shallow, mask)
    original = last(feature, model.indices, mask)
    base = host(decode(original, shallow, run_group=False))
    if check:
        np.testing.assert_allclose(base, host(model(model_input(end), mask)), rtol=0, atol=1e-6)

    # Both approximate views have the real rotated shallow skip. Only the deep
    # features are carried over. Decoding happens in the rotated coordinates.
    rotated_shallow = extract(end[::-1, ::-1])
    rotated_feature = ops.reverse(feature, (1, 2))
    rotated_last = last(rotated_feature, model.indices, mask)
    decode_replay = host(decode(ops.reverse(original, (1, 2)), rotated_shallow, run_group=False), rotated=True)
    group_replay = host(decode(rotated_last, rotated_shallow, run_group=False), rotated=True)
    early = (original + ops.reverse(rotated_last, (1, 2))) * 0.5
    group_early_mix = host(decode(early, shallow, run_group=False))

    # Swapping the side of reflection keeps the same shape and raw pixels.
    # Rotating the already padded canvas preserves the reflection placement.
    same_canvas = host(decode(prefix(model, rotated_shallow, mask), rotated_shallow), rotated=True)
    phase_only = host(model(model_input(start), mask), top, left)
    phase_and_rotation = host(model(model_input(start[::-1, ::-1]), mask), top, left, rotated=True)
    alternate = {"decode_replay": decode_replay, "group_replay": group_replay,
                 "same_canvas": same_canvas, "phase_only": phase_only,
                 "phase_and_rotation": phase_and_rotation}
    return {"single": base, "group_early_mix": group_early_mix,
            **{name: (base + view) * np.float32(0.5) for name, view in alternate.items()}}


def quality(high, results):
    ref = Image.fromarray(high)
    base = results["single"][4:-4, 4:-4] @ Y
    teacher_correction = results["same_canvas"][4:-4, 4:-4] @ Y - base
    t_norm = float(np.linalg.norm(teacher_correction))
    out = {}
    for name, pred in results.items():
        image = Image.fromarray(np.rint(255 * np.clip(pred, 0, 1)).astype(np.uint8))
        correction = pred[4:-4, 4:-4] @ Y - base
        c_norm = float(np.linalg.norm(correction))
        out[name] = {"psnr_ssim": list(map(float, metrics(ref, image))),
                     "correction_l2": c_norm,
                     "correction_cosine_to_same_canvas": (
                         float(np.dot(correction.ravel(), teacher_correction.ravel()) / (c_norm * t_norm))
                         if c_norm > 0 and t_norm > 0 else None)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use an unused output path")
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    prior = args.prior
    folded = prior / "teacher-folded.ckpt"
    kernel = prior / "kit/upsample-interior.npz"
    fold = json.loads((prior / "kit/drct_projection_fold_cpu.json").read_text())
    phase = json.loads((prior / "kit/drct_upsample_fold_probe_cpu.json").read_text())
    for path, expected in ((folded, fold["folded_sha256"]), (kernel, phase["coefficients_sha256"])):
        if digest(path) != expected:
            raise ValueError(f"Unrecognized weight file: {path}")
    model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
    for layer in model.layers:
        for block in layer.blocks:
            block.attn = FusedWindowAttention(block.attn)
    model.set_train(False)
    ids = CONFIRM_IDS if args.confirm else IDS
    val = (prior if args.confirm else args.experiment) / "val"
    plan = json.loads(args.plan.read_text())
    record = {"device": "Ascend", "mindspore": ms.__version__, "ids": list(ids),
              "code_sha256": digest(Path(__file__)), "fused_code_sha256": digest(Path(__file__).with_name("probe_drct_fused_attention.py")),
              "weights": {p.name: digest(p) for p in (folded, kernel)},
              "plan_sha256": digest(args.plan), "rows": {}}
    if any(plan[name] != record[name] for name in ("code_sha256", "fused_code_sha256")):
        raise ValueError("Experiment scripts changed after registration")
    for i, key in enumerate(ids):
        low, high = load_pair(val / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                              val / f"DIV2K_valid_HR/{key}.png")
        hashes = {"lr": sha256(low.tobytes()).hexdigest(), "hr": sha256(high.tobytes()).hexdigest()}
        if hashes != plan["rows"][key]["pixel_sha256"]:
            raise ValueError(f"Input image differs from registration: {key}")
        predictions = variants(model, low, check=i == 0)
        row = {"lr_hw": list(low.shape[:2]), "pixel_sha256": hashes, "scores": quality(high, predictions)}
        record["rows"][key] = row
        save_record(args.output, record)
        print(key, {name: m["psnr_ssim"] for name, m in row["scores"].items()}, flush=True)
    rows = [row["scores"] for row in record["rows"].values()]
    base = np.array([row["single"]["psnr_ssim"] for row in rows])
    record["summary"] = {}
    for name in rows[0]:
        scores = np.array([row[name]["psnr_ssim"] for row in rows])
        deltas = scores - base
        record["summary"][name] = {"means": scores.mean(0).tolist(), "delta": deltas.mean(0).tolist(),
                                   "psnr_wins": int(np.sum(deltas[:, 0] > 0))}
    save_record(args.output, record)
    print("SUFFIX_DIAGNOSTIC_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
