"""Zero-initialized Cross-Window Large-Kernel + Global Channel Attention Bridge (CW-CAB) for folded DRCT-L."""

import argparse
import json
from pathlib import Path

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import DRCTLarge, shifted_mask
from profile_drct_depth import profile
from region_pilot import load_model


class CWCABBridge(nn.Cell):
    """Residual 9x9-RF cross-window spatial bottleneck + global channel gate, zero-initialized at output."""

    def __init__(self, channels: int = 180, bottleneck: int = 24, se_hidden: int = 16):
        super().__init__()
        self.reduce = nn.Conv2d(channels, bottleneck, 1, has_bias=True)
        self.act = nn.GELU(approximate=False)
        self.conv1 = nn.Conv2d(bottleneck, bottleneck, 5, pad_mode="pad", padding=2, has_bias=True)
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 5, pad_mode="pad", padding=2, has_bias=True)
        self.gate_fc1 = nn.Dense(channels, se_hidden)
        self.gate_fc2 = nn.Dense(se_hidden, bottleneck)
        self.expand = nn.Conv2d(
            bottleneck,
            channels,
            1,
            has_bias=True,
            weight_init="zeros",
            bias_init="zeros",
        )

    def construct(self, z):
        # z: (B, H, W, C)
        z_nchw = z.transpose(0, 3, 1, 2)
        feat = self.act(self.reduce(z_nchw))
        feat = self.act(self.conv1(feat))
        feat = self.act(self.conv2(feat))
        pooled = ops.mean(z_nchw, axis=(2, 3))
        gate = ops.sigmoid(self.gate_fc2(self.act(self.gate_fc1(pooled))))
        gate = gate.reshape(gate.shape[0], gate.shape[1], 1, 1)
        delta = self.expand(feat * gate).transpose(0, 2, 3, 1)
        return z + delta


class DRCTFoldedCWCAB(nn.Cell):
    """Folded DRCT-L backbone augmented with per-group zero-initialized CW-CAB bridges."""

    def __init__(self, groups: int = 12, bottleneck: int = 24, se_hidden: int = 16):
        super().__init__()
        self.backbone = DRCTLarge(groups=groups, fold_projections=True)
        self.bridges = nn.CellList([CWCABBridge(180, bottleneck, se_hidden) for _ in range(groups)])

    @property
    def layers(self):
        return self.backbone.layers

    def load_backbone(self, ckpt_path: Path):
        raw = ms.load_checkpoint(str(ckpt_path))
        expected = self.backbone.parameters_dict()
        needs_prefix = any(k.startswith("backbone.") for k in expected)
        mapped = {
            (("backbone." + k) if (needs_prefix and not k.startswith("backbone.")) else k): v
            for k, v in raw.items()
        }
        missing, unused = ms.load_param_into_net(self.backbone, mapped, strict_load=True)
        if missing or unused:
            raise ValueError(f"Backbone checkpoint mismatch for {ckpt_path}: missing={missing[:5]}, unused={unused[:5]}")
        return self

    def construct(self, image, mask):
        shallow = self.backbone.conv_first(image - self.backbone.mean)
        x = self.backbone.patch_norm(shallow.transpose(0, 2, 3, 1))
        for layer, bridge in zip(self.backbone.layers, self.bridges):
            x = bridge(layer(x, self.backbone.indices, mask))
        x = self.backbone.norm(x).transpose(0, 3, 1, 2)
        x = self.backbone.conv_after_body(x) + shallow
        return self.backbone.conv_last(self.backbone.upsample(self.backbone.conv_before_upsample(x))) + self.backbone.mean


def verify_cwcab_profile(folded_ckpt: Path | None = None, groups: int = 12, side: int = 64) -> dict:
    base = DRCTLarge(groups=groups, fold_projections=True)
    cwcab = DRCTFoldedCWCAB(groups=groups)
    if folded_ckpt is not None and groups == 12:
        load_model(base, folded_ckpt)
        cwcab.load_backbone(folded_ckpt)
    base.set_train(False)
    cwcab.set_train(False)

    rng = np.random.default_rng(20261206)
    inp = ms.Tensor(rng.uniform(0.0, 1.0, (1, 3, side, side)).astype(np.float32))
    mask = ms.Tensor(shifted_mask(side, side))
    out_base = base(inp, mask).asnumpy()
    out_cwcab = cwcab(inp, mask).asnumpy()
    zero_step_max_abs = float(np.max(np.abs(out_base - out_cwcab)))
    if zero_step_max_abs != 0.0:
        raise ValueError(f"Expected exact 0.0 zero-step identity, got {zero_step_max_abs}")

    base_prof = profile(groups, side, fold_projections=True, model=base)
    cwcab_prof = profile(groups, side, fold_projections=True, model=cwcab)
    bridge_params = sum(p.size for p in cwcab.bridges.trainable_params())
    return {
        "groups": groups,
        "lr_side": side,
        "zero_step_max_abs": zero_step_max_abs,
        "base_folded_params": base_prof["parameters"],
        "cwcab_train_params": cwcab_prof["parameters"],
        "cwcab_deploy_params": cwcab_prof["parameters"] + 76_848,
        "bridge_params": bridge_params,
        "base_folded_gmac": base_prof["total_mac"] / 1e9,
        "cwcab_gmac": cwcab_prof["total_mac"] / 1e9,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--side", type=int, default=64)
    args = parser.parse_args()
    ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)
    print(json.dumps(verify_cwcab_profile(args.ckpt, args.groups, args.side), indent=2))


if __name__ == "__main__":
    main()
