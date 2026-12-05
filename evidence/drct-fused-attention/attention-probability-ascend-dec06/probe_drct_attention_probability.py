"""Test whether mixing two positional attention distributions helps ×4 DRCT."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import mindspore as ms
from mindspore import nn, ops
import numpy as np
from PIL import Image

from drct_l import DRCTLarge, WINDOW, shifted_mask
from drct_polyphase_tail import install_polyphase_tail
from evaluate_set14 import metrics
from pilot_drct_head import save_record
from probe_drct_fused_attention import infer
from region_pilot import digest, load_model
from train_div2k import load_pair


IMAGES = ("0811", "0841", "0871", "0891")
SIZE = 128
STRENGTHS = (0.125, 0.5)


class DirectionalAttention(nn.Cell):
    def __init__(self, original, mix=0.5):
        super().__init__()
        self.qkv = original.qkv
        self.proj = original.proj
        self.relative_position_bias_table = original.relative_position_bias_table
        self.heads = original.heads
        self.scale = original.scale
        self.mix = mix
        self.average_probabilities = True

    def construct(self, tokens, indices, mask):
        windows, count, width = tokens.shape
        qkv = self.qkv(tokens).reshape(windows, count, 3, self.heads, width // self.heads)
        q, k, v = ops.unbind(qkv.transpose(2, 0, 3, 1, 4), dim=0)
        content = ops.matmul(q * self.scale, k.swapaxes(-1, -2))
        if mask is not None:
            content = content.reshape(-1, mask.shape[0], self.heads, count, count)
            content = (content + mask[None, :, None, :, :]).reshape(windows, self.heads, count, count)
        bias = ops.gather(self.relative_position_bias_table, indices, 0).transpose(2, 0, 1)
        reverse = ops.reverse(bias, (1, 2))
        if self.mix == 0:
            weights = ops.softmax(content + bias, axis=-1)
        elif self.average_probabilities:
            normal = ops.softmax(content + bias, axis=-1)
            opposite = ops.softmax(content + reverse, axis=-1)
            weights = (1 - self.mix) * normal + self.mix * opposite
        else:
            weights = ops.softmax(content + ((1 - self.mix) * bias + self.mix * reverse), axis=-1)
        features = ops.matmul(weights, v).swapaxes(1, 2).reshape(windows, count, width)
        return self.proj(features)


def check_operator(model):
    rng = np.random.default_rng(1206)
    additive = ms.Tensor(shifted_mask(2 * WINDOW, 2 * WINDOW))
    errors = []
    for block in model.layers[0].blocks:
        original = block.attn
        candidate = DirectionalAttention(original)
        shape = (additive.shape[0], WINDOW**2, original.proj.in_channels)
        x = ms.Tensor(rng.normal(0, 0.4, shape).astype(np.float32))
        for mask in (None, additive):
            normal = original(x, model.indices, mask)
            reversed_mask = None if mask is None else ops.reverse(mask, (1, 2))
            reverse = original(ops.reverse(x, (1,)), model.indices, reversed_mask)
            expected = 0.5 * (normal + ops.reverse(reverse, (1,)))
            actual = candidate(x, model.indices, mask)
            delta = actual.asnumpy() - expected.asnumpy()
            error = float(np.linalg.norm(delta) / max(np.linalg.norm(expected.asnumpy()), 1e-8))
            if not np.isfinite(error) or error > 5e-5:
                raise ValueError(f"Shared QK/AV attention disagrees with the two-forward reference: {error}")
            errors.append(error)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "experiment", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    kit = args.prior / "kit"
    folded, kernel = args.prior / "teacher-folded.ckpt", kit / "upsample-interior.npz"
    fold_meta = json.loads((kit / "drct_projection_fold_cpu.json").read_text())
    tail_meta = json.loads((kit / "drct_upsample_fold_probe_cpu.json").read_text())
    weights = {"folded": digest(folded), "kernel": digest(kernel)}
    if weights != {"folded": fold_meta["folded_sha256"], "kernel": tail_meta["coefficients_sha256"]}:
        raise ValueError("Frozen checkpoint or kernel differs")
    ms.set_context(device_target="Ascend", mode=ms.PYNATIVE_MODE)
    baseline = install_polyphase_tail(load_model(DRCTLarge(fold_projections=True), folded), kernel)
    parity = check_operator(baseline)
    blocks = [block for group in baseline.layers for block in group.blocks]
    original = [block.attn for block in blocks]
    variants = [DirectionalAttention(attention) for attention in original]
    layout = json.loads((args.experiment / "images.json").read_text())
    root = args.experiment / "val"
    masks = (ms.Tensor(shifted_mask(SIZE, SIZE)), None, None)
    parameter_count = sum(p.size for p in baseline.trainable_params())
    record = {"device": "Ascend", "mindspore": ms.__version__, "source_sha256": digest(Path(__file__)),
              "weights": weights, "operator_relative_l2": parity, "parameters": parameter_count, "rows": {}}

    for image_id in IMAGES:
        lr, hr = load_pair(root / f"DIV2K_valid_LR_bicubic/X4/{image_id}x4.png",
                           root / f"DIV2K_valid_HR/{image_id}.png")
        if any(sha256(pixels.tobytes()).hexdigest() != layout[image_id][kind]
               for kind, pixels in (("lr", lr), ("hr", hr))):
            raise ValueError(f"{image_id}: input differs from frozen manifest")
        y, x = (((length - SIZE) // (2 * WINDOW)) * WINDOW for length in lr.shape[:2])
        low = lr[y:y+SIZE, x:x+SIZE]
        high = hr[4*y:4*(y+SIZE), 4*x:4*(x+SIZE)]
        target = Image.fromarray(high)

        def score(prediction):
            return list(map(float, metrics(target, Image.fromarray(prediction))))

        for block, layer in zip(blocks, original):
            block.attn = layer
        ordinary = infer(baseline, low, masks)
        scores = {"single": score(ordinary), "dual_180": score(infer(baseline, low, masks, dual=True))}
        for block, layer in zip(blocks, variants):
            block.attn = layer
            layer.mix = 0.0
        if sum(p.size for p in baseline.trainable_params()) != parameter_count:
            raise ValueError("Mixing changed the learned parameter count")
        if not np.array_equal(ordinary, infer(baseline, low, masks)):
            raise ValueError(f"{image_id}: zero mixing does not reproduce ordinary inference")
        for strength in STRENGTHS:
            for average in (False, True):
                for layer in variants:
                    layer.mix = strength
                    layer.average_probabilities = average
                name = "probabilities" if average else "logits"
                scores[f"{name}_{strength}"] = score(infer(baseline, low, masks))
        record["rows"][image_id] = {"crop_yx": [y, x], "lr_hw": [SIZE, SIZE], "scores": scores,
                                     "lr_sha256": sha256(low.tobytes()).hexdigest(),
                                     "hr_sha256": sha256(high.tobytes()).hexdigest()}
        save_record(args.output, record)
        print(image_id, scores, flush=True)
    for strength in STRENGTHS:
        scores = [row["scores"] for row in record["rows"].values()]
        key, control = f"probabilities_{strength}", f"logits_{strength}"
        gain = [row[key][0] - row["single"][0] for row in scores]
        print(strength, "PSNR gain", mean(gain), "win count", sum(item > 0 for item in gain),
              "SSIM gain", mean(row[key][1] - row["single"][1] for row in scores),
              "PSNR above logit control", mean(row[key][0] - row[control][0] for row in scores), flush=True)
    print("ATTENTION_PROBABILITY_COMPLETE", digest(args.output), flush=True)


if __name__ == "__main__":
    main()
