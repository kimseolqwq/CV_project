"""Trainable, batch-capable, polyphase & FlashAttention-ready HAT-Slim architecture."""

import json
from pathlib import Path
from types import SimpleNamespace

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import WINDOW, partition, reflect_pad_rgb, shift_windows, shifted_mask, unpartition
from drct_polyphase_tail import PolyphaseTail
from hat_l_mindspore import HEADS, HEAD_WIDTH, MARGIN, OVERLAP, WIDTH, overlap_indices
from probe_drct_fold_upsampler import coefficients as fold_tail_coefficients
from probe_drct_fused_attention import FusedWindowAttention


CHUNK_WINDOWS = 64


class FastWeights:
    """Load FP32 HAT-L weights from archive using native nn.Conv2d layers."""

    def __init__(self, archive):
        self.archive = archive
        self.used = set()

    def tensor(self, key: str) -> ms.Tensor:
        self.used.add(key)
        value = self.archive[key]
        if value.dtype != np.float32:
            raise ValueError(f"Expected FP32 parameter {key}, got {value.dtype}")
        return ms.Tensor(value)

    def indices(self, key: str, size: int) -> ms.Tensor:
        self.used.add(key)
        return ms.Tensor(np.remainder(self.archive[key], size).astype(np.int32))

    def dense(self, key: str) -> nn.Dense:
        weight = self.tensor(key + ".weight")
        return nn.Dense(weight.shape[1], weight.shape[0], weight_init=weight, bias_init=self.tensor(key + ".bias"))

    def conv(self, key: str) -> nn.Conv2d:
        weight = self.tensor(key + ".weight")
        bias = self.tensor(key + ".bias")
        out_c, in_c, k, _ = weight.shape
        return nn.Conv2d(
            in_c,
            out_c,
            k,
            stride=1,
            pad_mode="pad" if k > 1 else "valid",
            padding=k // 2 if k > 1 else 0,
            has_bias=True,
            weight_init=weight,
            bias_init=bias,
        )

    def norm(self, key: str) -> nn.LayerNorm:
        return nn.LayerNorm(
            (WIDTH,),
            epsilon=1e-5,
            gamma_init=self.tensor(key + ".weight"),
            beta_init=self.tensor(key + ".bias"),
        )

    def mlp(self, key: str) -> nn.SequentialCell:
        return nn.SequentialCell(self.dense(key + ".fc1"), nn.GELU(approximate=False), self.dense(key + ".fc2"))


def batch_attention(query, key, value, bias, mask=None):
    """Multi-head window attention supporting B >= 1 batches cleanly."""

    def heads(tokens):
        return tokens.reshape(tokens.shape[0], tokens.shape[1], HEADS, HEAD_WIDTH).transpose(0, 2, 1, 3)

    q, k, v = (heads(tokens) for tokens in (query, key, value))
    if mask is not None and mask.shape[0] != q.shape[0]:
        nw = mask.shape[0]
        if q.shape[0] % nw != 0:
            raise ValueError(f"Mask windows {nw} do not divide query batch windows {q.shape[0]}")
        mask = ops.tile(mask, (q.shape[0] // nw, 1, 1))
    scale = ms.Tensor(HEAD_WIDTH ** -0.5, q.dtype)
    total_w = q.shape[0]
    if total_w <= CHUNK_WINDOWS:
        scores = ops.matmul(q * scale, k.swapaxes(-1, -2)) + bias
        if mask is not None:
            scores = scores + mask[:, None]
        mixed = ops.matmul(ops.softmax(scores, axis=-1), v)
    else:
        out = []
        for start in range(0, total_w, CHUNK_WINDOWS):
            end = start + CHUNK_WINDOWS
            scores = ops.matmul(q[start:end] * scale, k[start:end].swapaxes(-1, -2)) + bias
            if mask is not None:
                scores = scores + mask[start:end, None]
            out.append(ops.matmul(ops.softmax(scores, axis=-1), v[start:end]))
        mixed = ops.concat(out, axis=0)
    return mixed.swapaxes(1, 2).reshape(query.shape[0], query.shape[1], WIDTH)


class HABAttention(nn.Cell):
    """Standard shifted/unshifted window attention subcell for HybridAttention."""

    def __init__(self, weights: FastWeights, key: str):
        super().__init__()
        self.heads = HEADS
        self.scale = HEAD_WIDTH ** -0.5
        self.qkv = weights.dense(key + ".qkv")
        self.proj = weights.dense(key + ".proj")
        param_name = key.replace(".", "_") + "_rpb"
        self.relative_position_bias_table = ms.Parameter(
            weights.tensor(key + ".relative_position_bias_table"),
            name=param_name,
        )

    def construct(self, tokens, indices, mask=None):
        qkv = self.qkv(tokens).reshape(tokens.shape[0], WINDOW ** 2, 3, WIDTH).transpose(2, 0, 1, 3)
        q, k, v = ops.unbind(qkv, dim=0)
        bias = ops.gather(self.relative_position_bias_table, indices, 0).transpose(2, 0, 1)
        return self.proj(batch_attention(q, k, v, bias, mask))


class OCAAttention(nn.Cell):
    """Overlapping cross-attention QK+AV subcell supporting B >= 1."""

    def __init__(self, weights: FastWeights, key: str):
        super().__init__()
        self.proj = weights.dense(key + ".proj")
        param_name = key.replace(".", "_") + "_rpb"
        self.relative_position_bias_table = ms.Parameter(
            weights.tensor(key + ".relative_position_bias_table"),
            name=param_name,
        )

    def construct(self, q, k, v, indices):
        bias = ops.gather(self.relative_position_bias_table, indices, 0).transpose(2, 0, 1)
        return self.proj(batch_attention(q, k, v, bias))


class BatchHybridAttention(nn.Cell):
    """HAT HybridAttention block supporting arbitrary batch size and fused FlashAttention."""

    def __init__(self, weights: FastWeights, key: str, shifted: bool):
        super().__init__()
        self.shifted = shifted
        self.norm1 = weights.norm(key + ".norm1")
        self.attn = HABAttention(weights, key + ".attn")
        self.spatial = nn.SequentialCell(
            weights.conv(key + ".conv_block.cab.0"),
            nn.GELU(approximate=False),
            weights.conv(key + ".conv_block.cab.2"),
        )
        self.channel = nn.SequentialCell(
            weights.conv(key + ".conv_block.cab.3.attention.1"),
            nn.ReLU(),
            weights.conv(key + ".conv_block.cab.3.attention.3"),
        )
        self.norm2 = weights.norm(key + ".norm2")
        self.mlp = weights.mlp(key + ".mlp")

    def construct(self, x, indices, mask):
        features = self.norm1(x)
        conv = self.spatial(features.transpose(0, 3, 1, 2))
        logits = self.channel(ops.mean(conv, axis=(2, 3), keep_dims=True))
        conv = conv * ops.sigmoid(ops.maximum(ops.minimum(logits, 60.0), -60.0))
        windows = shift_windows(features, WINDOW // 2) if self.shifted else features
        mixed = self.attn(partition(windows), indices, mask if self.shifted else None)
        spatial = unpartition(mixed, x.shape)
        if self.shifted:
            spatial = shift_windows(spatial, -WINDOW // 2)
        x = x + spatial + 0.01 * conv.transpose(0, 2, 3, 1)
        return x + self.mlp(self.norm2(x))


class BatchOverlappingAttention(nn.Cell):
    """HAT OverlappingCrossAttention block supporting B >= 1 batch dimension."""

    def __init__(self, weights: FastWeights, key: str):
        super().__init__()
        self.norm1 = weights.norm(key + ".norm1")
        self.qkv = weights.dense(key + ".qkv")
        self.oca = OCAAttention(weights, key)
        self.norm2 = weights.norm(key + ".norm2")
        self.mlp = weights.mlp(key + ".mlp")

    def construct(self, x, indices, overlap):
        bsz = x.shape[0]
        features = self.norm1(x)
        qkv = self.qkv(features)
        q = partition(qkv[..., :WIDTH])
        kv = ops.pad(qkv[..., WIDTH:].transpose(0, 3, 1, 2), (MARGIN,) * 4)
        kv = kv.transpose(0, 2, 3, 1).reshape(bsz, -1, 2 * WIDTH)
        windows = ops.gather(kv, overlap, 1).reshape(-1, OVERLAP * OVERLAP, 2 * WIDTH)
        k, v = windows[..., :WIDTH], windows[..., WIDTH:]
        mixed = self.oca(q, k, v, indices)
        x = x + unpartition(mixed, x.shape)
        return x + self.mlp(self.norm2(x))


class BatchHybridGroup(nn.Cell):
    """Residual Hybrid Attention Group (RHAG) preserving exact HAT-L layer indexing."""

    def __init__(self, weights: FastWeights, key: str):
        super().__init__()
        root = key + ".residual_group"
        self.blocks = nn.CellList([BatchHybridAttention(weights, f"{root}.blocks.{i}", bool(i % 2)) for i in range(6)])
        self.overlap_attn = BatchOverlappingAttention(weights, root + ".overlap_attn")
        self.conv = weights.conv(key + ".conv")

    def construct(self, x, sa, oca, mask, overlap):
        hidden = x
        for block in self.blocks:
            hidden = block(hidden, sa, mask)
        hidden = self.overlap_attn(hidden, oca, overlap)
        return x + self.conv(hidden.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)


FusedHABAttention = FusedWindowAttention


def install_hat_fused_attention(model):
    """Replace all HABAttention cells in HATSlim with Ascend PSE-compensated FusedWindowAttention."""
    for group in model.groups:
        for block in group.blocks:
            block.attn = FusedWindowAttention(block.attn)
    model.set_train(False)
    return model


def extract_hat_polyphase_kernel(model) -> tuple[np.ndarray, np.ndarray]:
    """Extract the exact 5x5 polyphase interior kernel for HAT's linear tail[2:]."""
    if isinstance(model.tail[2], PolyphaseTail):
        raise ValueError("Polyphase tail already installed")
    proxy = SimpleNamespace(
        upsample={0: model.tail[2], 2: model.tail[4]},
        conv_last=model.tail[6],
    )
    return fold_tail_coefficients(proxy)


def install_hat_polyphase_tail(model, kernel_source):
    """Install 5x5 polyphase interior tail onto tail[2:], preserving boundary parity."""
    if isinstance(model.tail[2], PolyphaseTail):
        return model
    if isinstance(kernel_source, (str, Path)):
        with np.load(kernel_source, allow_pickle=False) as z:
            weight, bias = z["weight"].copy(), z["bias"].copy()
    else:
        weight, bias = kernel_source
    upsample_cell = nn.SequentialCell(model.tail[2], model.tail[3], model.tail[4], model.tail[5])
    poly = PolyphaseTail(upsample_cell, model.tail[6], weight, bias)
    model.tail = nn.SequentialCell(model.tail[0], model.tail[1], poly)
    model.set_train(False)
    return model


class HATSlim(nn.Cell):
    """Depth-selectable, batch-capable HAT-L variant with optional intermediate group feature readout."""

    def __init__(self, archive, keep_indices=None):
        super().__init__()
        self.keep_indices = tuple(range(12) if keep_indices is None else [int(i) for i in keep_indices])
        if not self.keep_indices or any(i < 0 or i >= 12 for i in self.keep_indices):
            raise ValueError(f"Invalid keep_indices: {self.keep_indices}")
        weights = FastWeights(archive)
        self.sa = weights.indices("relative_position_index_SA", (2 * WINDOW - 1) ** 2)
        self.oca = weights.indices("relative_position_index_OCA", (WINDOW + OVERLAP - 1) ** 2)
        self.mean = ms.Tensor(np.array([0.4488, 0.4371, 0.4040], np.float32).reshape(1, 3, 1, 1))
        self.conv_first = weights.conv("conv_first")
        self.patch_norm = weights.norm("patch_embed.norm")
        self.groups = nn.CellList([BatchHybridGroup(weights, f"layers.{i}") for i in self.keep_indices])
        self.norm = weights.norm("norm")
        self.conv_after_body = weights.conv("conv_after_body")
        self.tail = nn.SequentialCell(
            weights.conv("conv_before_upsample.0"),
            nn.LeakyReLU(alpha=0.01),
            weights.conv("upsample.0"),
            nn.PixelShuffle(2),
            weights.conv("upsample.2"),
            nn.PixelShuffle(2),
            weights.conv("conv_last"),
        )
        expected_layers = {f"layers.{i}." for i in self.keep_indices}
        unexpected = [
            k
            for k in weights.used
            if k.startswith("layers.") and not any(k.startswith(p) for p in expected_layers)
        ]
        if unexpected:
            raise ValueError(f"Loaded unexpected layer weights: {unexpected[:5]}")
        names = [p.name for p in self.trainable_params()]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate trainable parameter names detected in HATSlim")

    def construct(self, image, mask, overlap, return_features: bool = False):
        shallow = self.conv_first(image - self.mean)
        x = self.patch_norm(shallow.transpose(0, 2, 3, 1))
        feats = []
        for group in self.groups:
            x = group(x, self.sa, self.oca, mask, overlap)
            if return_features:
                feats.append(x)
        x = self.conv_after_body(self.norm(x).transpose(0, 3, 1, 2)) + shallow
        sr = self.tail(x) + self.mean
        if return_features:
            return sr, feats
        return sr


def prepare_hat_batch_geometry(height: int, width: int, batch: int = 1, fused: bool = False):
    """Build window mask and OCA overlap gather table for given HxW and batch size."""
    if height % WINDOW or width % WINDOW:
        raise ValueError(f"Expected multiple of {WINDOW}, got {height}x{width}")
    additive = shifted_mask(height, width)
    if batch > 1:
        additive = np.tile(additive, (batch, 1, 1))
    mask = ms.Tensor(additive[:, None] < 0) if fused else ms.Tensor(additive)
    overlap = ms.Tensor(overlap_indices(height, width))
    return mask, overlap


def predict_hat_whole(model: HATSlim, rgb_u8: np.ndarray, fused: bool = False) -> np.ndarray:
    """Reflect-pad LR uint8 image to multiple of 16, run HATSlim, and return HWC float32 prediction."""
    h, w = rgb_u8.shape[:2]
    padded = reflect_pad_rgb(rgb_u8)
    mask, overlap = prepare_hat_batch_geometry(*padded.shape[:2], batch=1, fused=fused)
    img = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255.0)
    out = model(ms.Tensor(img), mask, overlap).asnumpy()[0, :, : 4 * h, : 4 * w].transpose(1, 2, 0)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite HATSlim output")
    return out


def profile_hat_slim(model: HATSlim, side: int = 64) -> dict:
    """Count parameters and executed MACs on a side x side LR input (1x3xHxW)."""
    from collections import Counter

    model.set_train(False)
    counts = Counter()
    calls = Counter()
    handles = []

    def record(cell):
        def hook(_name, inputs, output):
            if isinstance(cell, nn.Conv2d):
                kind = "convolution"
                mac = int(output.size * np.prod(cell.weight.shape[1:]))
            elif isinstance(cell, nn.Dense):
                kind = "linear"
                mac = int(output.size * cell.weight.shape[1])
            elif isinstance(cell, HABAttention):
                kind = "hab_qk_and_av"
                windows, tokens, width = inputs[0].shape
                mac = int(2 * windows * tokens * tokens * width)
            elif isinstance(cell, OCAAttention):
                kind = "oca_qk_and_av"
                q_in, k_in = inputs[0], inputs[1]
                windows, nq, width = q_in.shape
                nk = k_in.shape[1]
                mac = int(2 * windows * nq * nk * width)
            else:
                return
            counts[kind] += mac
            calls[kind] += 1

        return hook

    for _, cell in model.cells_and_names():
        if isinstance(cell, (nn.Conv2d, nn.Dense, HABAttention, OCAAttention)):
            handles.append(cell.register_forward_hook(record(cell)))
    try:
        low = ms.Tensor(np.zeros((1, 3, side, side), dtype=np.float32))
        mask, overlap = prepare_hat_batch_geometry(side, side, batch=1, fused=False)
        out = model(low, mask, overlap).asnumpy()
    finally:
        for h in handles:
            h.remove()
    if out.shape != (1, 3, 4 * side, 4 * side):
        raise RuntimeError(f"Unexpected output shape {out.shape}")
    return {
        "keep_indices": list(model.keep_indices),
        "groups": len(model.keep_indices),
        "lr_side": side,
        "parameters": sum(p.size for p in model.trainable_params()),
        "mac": dict(counts),
        "calls": dict(calls),
        "total_mac": int(sum(counts.values())),
        "total_gmac": float(sum(counts.values()) / 1e9),
    }


def _check_hat_slim_local(hat_ema_path: Path, keep_indices: list[int]):
    """Run local parameter/GMAC/batch/polyphase verification on real hat-l-ema.npz."""
    ms.set_context(device_target="CPU", mode=ms.PYNATIVE_MODE)
    with np.load(hat_ema_path, allow_pickle=False) as archive:
        model = HATSlim(archive, keep_indices=keep_indices)
        base_prof = profile_hat_slim(model, side=64)

        # Verify batch=2 equivalence on 32x32
        rng = np.random.default_rng(20261207)
        x_np = rng.uniform(0.0, 1.0, (2, 3, 32, 32)).astype(np.float32)
        m1, ov = prepare_hat_batch_geometry(32, 32, batch=1)
        m2, _ = prepare_hat_batch_geometry(32, 32, batch=2)
        y_b2, feats_b2 = model(ms.Tensor(x_np), m2, ov, return_features=True)
        y_b2_np = y_b2.asnumpy()
        y0_np, f0 = model(ms.Tensor(x_np[:1]), m1, ov, return_features=True)
        y1_np, f1 = model(ms.Tensor(x_np[1:2]), m1, ov, return_features=True)
        y_b1_cat = np.concatenate([y0_np.asnumpy(), y1_np.asnumpy()], axis=0)
        batch_max_abs = float(np.max(np.abs(y_b2_np - y_b1_cat)))
        feat_max_abs = max(
            float(np.max(np.abs(fb.asnumpy() - np.concatenate([fa.asnumpy(), fc.asnumpy()], axis=0))))
            for fb, fa, fc in zip(feats_b2, f0, f1)
        )

        # Verify 5x5 polyphase refold parity + profile
        weight, bias = extract_hat_polyphase_kernel(model)
        install_hat_polyphase_tail(model, (weight, bias))
        poly_prof = profile_hat_slim(model, side=64)
        poly_y = model(ms.Tensor(x_np[:1]), m1, ov).asnumpy()
        poly_max_abs = float(np.max(np.abs(poly_y - y0_np.asnumpy())))
        u8_a = np.rint(np.clip(y0_np.asnumpy(), 0.0, 1.0) * 255.0).astype(np.int16)
        u8_b = np.rint(np.clip(poly_y, 0.0, 1.0) * 255.0).astype(np.int16)
        poly_u8_diff = int(np.max(np.abs(u8_a - u8_b)))

    return {
        "keep_indices": keep_indices,
        "base_profile": base_prof,
        "polyphase_profile": poly_prof,
        "batch2_out_max_abs": batch_max_abs,
        "batch2_feat_max_abs": feat_max_abs,
        "polyphase_32x32_max_abs": poly_max_abs,
        "polyphase_32x32_u8_diff": poly_u8_diff,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hat_ema", type=Path)
    parser.add_argument("--keep-indices", default="0,2,4,6,8,10,11")
    args = parser.parse_args()
    keep = [int(x) for x in args.keep_indices.split(",") if x.strip()]
    print(json.dumps(_check_hat_slim_local(args.hat_ema, keep), indent=2))


if __name__ == "__main__":
    main()
