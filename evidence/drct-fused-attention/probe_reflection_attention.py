"""Screen reflection-aware attention on fixed DIV2K development crops."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, reflect_pad_rgb, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import luminance, metrics
from pilot_drct_head import save_record
from region_pilot import digest, load_model
from train_div2k import load_pair


IDS = ("0807", "0819", "0831", "0843", "0855", "0867", "0879", "0891")
CROP = (73, 91)


class WithMask(nn.Cell):
    def __init__(self, attention, mask):
        super().__init__()
        self.attention = attention
        self.mask = mask

    def construct(self, tokens, indices, mask):
        return self.attention(tokens, indices, self.mask)


def window_vectors(values, shift):
    h, w = values.shape
    array = np.roll(values, (-shift, -shift), axis=(0, 1))
    return array.reshape(h // WINDOW, WINDOW, w // WINDOW, WINDOW).transpose(0, 2, 1, 3).reshape(-1, WINDOW**2)


def masks(h, w):
    pad_h, pad_w = (-h) % WINDOW, (-w) % WINDOW
    origin = np.pad(np.arange(h*w).reshape(h, w), ((0, pad_h), (0, pad_w)), mode="reflect")
    real = np.pad(np.ones((h, w), dtype=bool), ((0, pad_h), (0, pad_w)))
    cyclic = shifted_mask(*origin.shape)
    arms = {"ordinary": (None, cyclic), "deduplicate": [], "real_keys_only": []}
    for shift, base in ((0, np.zeros_like(cyclic)), (WINDOW // 2, cyclic)):
        ids = window_vectors(origin, shift)
        observed = window_vectors(real, shift)
        soft = base.copy()
        hard = base.copy()
        for index, (keys, valid) in enumerate(zip(ids, observed)):
            remaining = np.ones(WINDOW**2, dtype=bool)
            while remaining.any():
                query = np.flatnonzero(remaining)[0]
                group = base[index, query] == 0
                if not np.array_equal(base[index, group] == 0, np.broadcast_to(group, (group.sum(), group.size))):
                    raise ValueError("Cyclic mask must partition each window")
                _, map_to_origin, counts = np.unique(keys[group], return_inverse=True, return_counts=True)
                prior = -np.log(counts[map_to_origin])
                np.testing.assert_allclose(np.bincount(map_to_origin, weights=np.exp(prior)), 1)
                soft[index][np.ix_(group, group)] = prior[None, :]
                if valid[group].any():
                    hard[index][np.ix_(group, group & ~valid)] = -100
                remaining[group] = False
        if (np.min((hard == 0).sum(axis=-1)) == 0
                or not np.array_equal(soft[base < 0], base[base < 0])
                or not np.array_equal(hard[base < 0], base[base < 0])):
            raise ValueError("Reflection mask invalidated a group")
        arms["deduplicate"].append(soft)
        arms["real_keys_only"].append(hard)
    return arms


def predict(model, low, shift_mask):
    h, w = low.shape[:2]
    padded = reflect_pad_rgb(low)
    data = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    sr = model(ms.Tensor(data), shift_mask)[0, :, :4*h, :4*w].asnumpy().transpose(1, 2, 0)
    if not np.isfinite(sr).all():
        raise ValueError("Nonfinite output")
    return np.rint(np.clip(sr, 0, 1) * 255).astype(np.uint8)


def image_hash(value):
    return sha256(value.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    project = args.project
    ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE, runtime_num_threads=3)
    folded = project / "runs/drct-fold-projections/teacher-folded.ckpt"
    kernel = folded.with_name("upsample-interior.npz")
    results = project / "CV_project/results"
    for path, name, key in (
        (folded, "drct_projection_fold_cpu.json", "folded_sha256"),
        (kernel, "drct_upsample_fold_probe_cpu.json", "coefficients_sha256"),
    ):
        if digest(path) != json.loads((results / name).read_text())[key]:
            raise ValueError(f"Unexpected asset {path}")
    aligned = masks(32, 48)
    for arm in ("deduplicate", "real_keys_only"):
        np.testing.assert_array_equal(aligned[arm][0], 0)
        np.testing.assert_array_equal(aligned[arm][1], aligned["ordinary"][1])

    models = {}
    for name, (full, shifted) in masks(*CROP).items():
        model = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
        if full is not None:
            mask = ms.Tensor(full)
            for layer in model.layers:
                for block in layer.blocks:
                    if not block.shifted:
                        block.attn = WithMask(block.attn, mask)
        model.set_train(False)
        if sum(param.size for param in model.trainable_params()) != 23565039:
            raise ValueError("Model parameter count changed")
        models[name] = (model, ms.Tensor(shifted))

    record = {"device":"MindSpore CPU explicit attention", "mindspore":ms.__version__,
              "folded_sha256":digest(folded), "kernel_sha256":digest(kernel),
              "source_sha256":digest(Path(__file__)), "ids":IDS, "lr_crop_hw":CROP,
              "boundary_width_lr":WINDOW, "rows":{}}
    data = project / "data/DIV2K"
    for key in IDS:
        h, w = CROP
        lr, hr = load_pair(data / f"DIV2K_valid_LR_bicubic/X4/{key}x4.png",
                           data / f"DIV2K_valid_HR/{key}.png")
        y, x = (lr.shape[0] - h) // 2, (lr.shape[1] - w) // 2
        lr = lr[y:y+h, x:x+w]
        hr = hr[4*y:4*(y+h), 4*x:4*(x+w)]
        gt = Image.fromarray(hr)
        reference_y = luminance(gt)
        yy, xx = np.indices(reference_y.shape)
        band = ((yy >= 4*(h-WINDOW)) | (xx >= 4*(w-WINDOW)))[4:-4, 4:-4]
        row = {"lr_top_left":[y,x], "lr_sha256":image_hash(lr), "hr_sha256":image_hash(hr), "arms":{}}
        for name, (model, mask) in models.items():
            sr = predict(model, lr, mask)
            image = Image.fromarray(sr)
            error = (luminance(image) - reference_y)[4:-4, 4:-4]**2
            row["arms"][name] = {"full":list(map(float, metrics(gt, image))),
                                 "pad_side_mse_y":float(error[band].mean()),
                                 "remaining_mse_y":float(error[~band].mean()),
                                 "sr_sha256":image_hash(sr)}
        record["rows"][key] = row
        save_record(args.output, record)
        print(key, {arm:result["full"] for arm,result in row["arms"].items()}, flush=True)
    print("REFLECTION_ATTENTION_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
