"""MindSpore inference for the classical ×4 HAT-L EMA checkpoint.

The architecture follows the Apache-2.0 HAT release, commit 1638a9a.
"""

import mindspore as ms
from mindspore import nn, ops
import numpy as np

from drct_l import WINDOW, partition, shift_windows, shifted_mask, unpartition


WIDTH = 180
HEADS = 6
HEAD_WIDTH = WIDTH // HEADS
OVERLAP = 24
MARGIN = (OVERLAP - WINDOW) // 2
CHUNK_WINDOWS = 64


class FP32Conv2d(nn.Cell):
    """Use FP32 matrix multiplication for the teacher's stride-one convolution."""

    def __init__(self, weight, bias):
        super().__init__()
        self.weight = ms.Parameter(weight)
        self.bias = ms.Parameter(bias)
        self.kernel_size = weight.shape[2]

    def construct(self, x):
        batch, channels, height, width = x.shape
        kernel = self.kernel_size
        matrix = self.weight.reshape(self.weight.shape[0], -1).transpose(1, 0)
        if kernel == 1:
            pixels = x.transpose(0, 2, 3, 1).reshape(-1, channels)
            result = ops.matmul(pixels, matrix) + self.bias
            return result.reshape(batch, height, width, -1).transpose(0, 3, 1, 2)
        padded = ops.pad(x, (kernel // 2,) * 4)
        rows_per_chunk = max(1, 8192 // (batch * width))
        chunks = []
        for start in range(0, height, rows_per_chunk):
            stop = min(start + rows_per_chunk, height)
            neighbors = [padded[:, :, start + dy:stop + dy, dx:width + dx]
                         for dy in range(kernel) for dx in range(kernel)]
            pixels = ops.stack(neighbors, axis=-1).transpose(0, 2, 3, 1, 4)
            result = ops.matmul(pixels.reshape(-1, channels * kernel**2), matrix) + self.bias
            chunks.append(result.reshape(batch, stop - start, width, -1))
        return ops.concat(chunks, axis=1).transpose(0, 3, 1, 2)


class Weights:
    def __init__(self, archive):
        self.archive = archive
        self.used = set()

    def tensor(self, key):
        self.used.add(key)
        value = self.archive[key]
        if value.dtype != np.float32:
            raise ValueError(f"Expected FP32 parameter {key}")
        return ms.Tensor(value)

    def indices(self, key, size):
        self.used.add(key)
        return ms.Tensor(np.remainder(self.archive[key], size).astype(np.int32))

    def dense(self, key):
        weight = self.tensor(key + ".weight")
        return nn.Dense(weight.shape[1], weight.shape[0], weight_init=weight,
                        bias_init=self.tensor(key + ".bias"))

    def conv(self, key):
        return FP32Conv2d(self.tensor(key + ".weight"), self.tensor(key + ".bias"))

    def norm(self, key):
        return nn.LayerNorm((WIDTH,), epsilon=1e-5, gamma_init=self.tensor(key + ".weight"),
                            beta_init=self.tensor(key + ".bias"))

    def mlp(self, key):
        return nn.SequentialCell(self.dense(key + ".fc1"), nn.GELU(approximate=False),
                                 self.dense(key + ".fc2"))


def overlap_indices(height, width):
    y, x = np.meshgrid(np.arange(0, height, WINDOW), np.arange(0, width, WINDOW), indexing="ij")
    dy, dx = np.indices((OVERLAP, OVERLAP))
    stride = width + 2 * MARGIN
    origins = (y * stride + x).reshape(-1, 1)
    offsets = (dy * stride + dx).reshape(1, -1)
    return (origins + offsets).astype(np.int32)


def attention(query, key, value, bias, mask=None):
    def heads(tokens):
        return tokens.reshape(tokens.shape[0], tokens.shape[1], HEADS, HEAD_WIDTH).transpose(0, 2, 1, 3)

    q, k, v = (heads(tokens) for tokens in (query, key, value))
    out = []
    for start in range(0, q.shape[0], CHUNK_WINDOWS):
        end = start + CHUNK_WINDOWS
        scores = ops.matmul(q[start:end] * HEAD_WIDTH**-0.5, k[start:end].swapaxes(-1, -2)) + bias
        if mask is not None:
            scores = scores + mask[start:end, None]
        out.append(ops.matmul(ops.softmax(scores, axis=-1), v[start:end]))
    mixed = out[0] if len(out) == 1 else ops.concat(out, axis=0)
    return mixed.swapaxes(1, 2).reshape(query.shape)


class HybridAttention(nn.Cell):
    def __init__(self, weights, key, shifted):
        super().__init__()
        self.shifted = shifted
        self.norm1 = weights.norm(key + ".norm1")
        self.qkv = weights.dense(key + ".attn.qkv")
        self.proj = weights.dense(key + ".attn.proj")
        self.bias = ms.Parameter(weights.tensor(key + ".attn.relative_position_bias_table"))
        self.spatial = nn.SequentialCell(weights.conv(key + ".conv_block.cab.0"), nn.GELU(approximate=False),
                                         weights.conv(key + ".conv_block.cab.2"))
        self.channel = nn.SequentialCell(weights.conv(key + ".conv_block.cab.3.attention.1"), nn.ReLU(),
                                          weights.conv(key + ".conv_block.cab.3.attention.3"), nn.Sigmoid())
        self.norm2 = weights.norm(key + ".norm2")
        self.mlp = weights.mlp(key + ".mlp")

    def construct(self, x, indices, mask):
        features = self.norm1(x)
        conv = self.spatial(features.transpose(0, 3, 1, 2))
        conv = conv * self.channel(ops.mean(conv, axis=(2, 3), keep_dims=True))
        windows = shift_windows(features, WINDOW // 2) if self.shifted else features
        qkv = self.qkv(partition(windows)).reshape(-1, WINDOW**2, 3, WIDTH).transpose(2, 0, 1, 3)
        q, k, v = ops.unbind(qkv, dim=0)
        bias = ops.gather(self.bias, indices, 0).transpose(2, 0, 1)
        mixed = self.proj(attention(q, k, v, bias, mask if self.shifted else None))
        spatial = unpartition(mixed, x.shape)
        if self.shifted:
            spatial = shift_windows(spatial, -WINDOW // 2)
        x = x + spatial + 0.01 * conv.transpose(0, 2, 3, 1)
        return x + self.mlp(self.norm2(x))


class OverlappingAttention(nn.Cell):
    def __init__(self, weights, key):
        super().__init__()
        self.norm1 = weights.norm(key + ".norm1")
        self.qkv = weights.dense(key + ".qkv")
        self.proj = weights.dense(key + ".proj")
        self.bias = ms.Parameter(weights.tensor(key + ".relative_position_bias_table"))
        self.norm2 = weights.norm(key + ".norm2")
        self.mlp = weights.mlp(key + ".mlp")

    def construct(self, x, indices, overlap):
        features = self.norm1(x)
        qkv = self.qkv(features)
        q = partition(qkv[..., :WIDTH])
        kv = ops.pad(qkv[..., WIDTH:].transpose(0, 3, 1, 2), (MARGIN,) * 4)
        kv = kv.transpose(0, 2, 3, 1).reshape(1, -1, 2 * WIDTH)
        windows = ops.gather(kv, overlap, 1)[0]
        k, v = windows[..., :WIDTH], windows[..., WIDTH:]
        bias = ops.gather(self.bias, indices, 0).transpose(2, 0, 1)
        mixed = self.proj(unpartition(attention(q, k, v, bias), x.shape))
        x = x + mixed
        return x + self.mlp(self.norm2(x))


class HybridGroup(nn.Cell):
    def __init__(self, weights, key):
        super().__init__()
        root = key + ".residual_group"
        self.blocks = nn.CellList([HybridAttention(weights, f"{root}.blocks.{i}", bool(i % 2)) for i in range(6)])
        self.overlap_attn = OverlappingAttention(weights, root + ".overlap_attn")
        self.conv = weights.conv(key + ".conv")

    def construct(self, x, sa, oca, mask, overlap):
        hidden = x
        for block in self.blocks:
            hidden = block(hidden, sa, mask)
        hidden = self.overlap_attn(hidden, oca, overlap)
        return x + self.conv(hidden.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)


class HATLarge(nn.Cell):
    def __init__(self, archive):
        super().__init__()
        weights = Weights(archive)
        self.sa = weights.indices("relative_position_index_SA", (2 * WINDOW - 1)**2)
        self.oca = weights.indices("relative_position_index_OCA", (WINDOW + OVERLAP - 1)**2)
        self.mean = ms.Tensor(np.array([0.4488, 0.4371, 0.4040], np.float32).reshape(1, 3, 1, 1))
        self.conv_first = weights.conv("conv_first")
        self.patch_norm = weights.norm("patch_embed.norm")
        self.groups = nn.CellList([HybridGroup(weights, f"layers.{i}") for i in range(12)])
        self.norm = weights.norm("norm")
        self.conv_after_body = weights.conv("conv_after_body")
        self.tail = nn.SequentialCell(weights.conv("conv_before_upsample.0"), nn.LeakyReLU(alpha=0.01),
                                      weights.conv("upsample.0"), nn.PixelShuffle(2), weights.conv("upsample.2"),
                                      nn.PixelShuffle(2), weights.conv("conv_last"))
        if weights.used != set(archive.files):
            raise ValueError("Unexpected keys in HAT-L EMA archive")
        if sum(p.size for p in self.trainable_params()) != 40846575:
            raise ValueError("HAT-L EMA parameter count differs")

    def construct(self, image, mask, overlap):
        shallow = self.conv_first(image - self.mean)
        x = self.patch_norm(shallow.transpose(0, 2, 3, 1))
        for group in self.groups:
            x = group(x, self.sa, self.oca, mask, overlap)
        x = self.conv_after_body(self.norm(x).transpose(0, 3, 1, 2)) + shallow
        return self.tail(x) + self.mean


def prepare_hat_geometry(height, width):
    if height % WINDOW or width % WINDOW:
        raise ValueError("Expected window-aligned input size")
    return ms.Tensor(shifted_mask(height, width)), ms.Tensor(overlap_indices(height, width))
