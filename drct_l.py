"""MindSpore inference for DRCT-L x4. Upstream MIT license in third_party/DRCT-LICENSE.txt."""
import mindspore as ms
from mindspore import nn, ops
import numpy as np


WINDOW = 16
DEFAULT_MLP_WIDTHS = (360, 424, 488, 276, 308)


def relative_indices():
    y, x = np.indices((WINDOW, WINDOW), dtype=np.int32).reshape(2, -1)
    return ((y[:, None] - y + WINDOW - 1) * (2 * WINDOW - 1)
            + x[:, None] - x + WINDOW - 1)


def shifted_mask(height, width):
    """Cyclic shift must not allow attention across opposite boundaries."""
    labels = np.zeros((height, width), dtype=np.int32)
    regions = (slice(None, -WINDOW), slice(-WINDOW, -WINDOW // 2), slice(-WINDOW // 2, None))
    for row, ys in enumerate(regions):
        for col, xs in enumerate(regions):
            labels[ys, xs] = 3 * row + col
    windows = labels.reshape(height // WINDOW, WINDOW, width // WINDOW, WINDOW)
    windows = windows.transpose(0, 2, 1, 3).reshape(-1, WINDOW**2)
    return np.where(windows[:, :, None] == windows[:, None, :], 0, -100).astype(np.float32)


def partition(x):
    b, h, w, c = x.shape
    chunks = x.reshape(b, h // WINDOW, WINDOW, w // WINDOW, WINDOW, c)
    return chunks.transpose(0, 1, 3, 2, 4, 5).reshape(-1, WINDOW**2, c)


def unpartition(x, shape):
    b, h, w, c = shape
    chunks = x.reshape(b, h // WINDOW, w // WINDOW, WINDOW, WINDOW, c)
    return chunks.transpose(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


def shift_windows(x, offset):
    # Slice/concat implements a cyclic shift on CPU as well as Ascend.
    x = ops.concat((x[:, offset:, :, :], x[:, :offset, :, :]), axis=1)
    return ops.concat((x[:, :, offset:, :], x[:, :, :offset, :]), axis=2)


class WindowAttention(nn.Cell):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.scale = (width // heads) ** -0.5
        self.qkv = nn.Dense(width, width * 3)
        self.proj = nn.Dense(width, width)
        self.relative_position_bias_table = ms.Parameter(
            ms.Tensor(np.zeros(((2 * WINDOW - 1)**2, heads), np.float32))
        )

    def construct(self, tokens, indices, mask):
        windows, n, width = tokens.shape
        qkv = self.qkv(tokens).reshape(windows, n, 3, self.heads, width // self.heads)
        q, k, v = ops.unbind(qkv.transpose(2, 0, 3, 1, 4), dim=0)
        attention = ops.matmul(q * self.scale, k.swapaxes(-1, -2))
        bias = ops.gather(self.relative_position_bias_table, indices, 0)
        attention = attention + bias.transpose(2, 0, 1)
        if mask is not None:
            attention = attention.reshape(-1, mask.shape[0], self.heads, n, n)
            attention = (attention + mask[None, :, None, :, :]).reshape(windows, self.heads, n, n)
        mixed = ops.matmul(ops.softmax(attention, axis=-1), v)
        return self.proj(mixed.swapaxes(1, 2).reshape(windows, n, width))


class SwinBlock(nn.Cell):
    def __init__(self, width, heads, ratio, shifted, hidden_width=None, projected_width=None):
        super().__init__()
        hidden_width = width * ratio if hidden_width is None else hidden_width
        self.shifted = shifted
        self.norm1 = nn.LayerNorm((width,), epsilon=1e-5)
        self.attn = WindowAttention(width, heads)
        self.norm2 = nn.LayerNorm((width,), epsilon=1e-5)
        self.fc1 = nn.Dense(width, hidden_width)
        self.act = nn.GELU(approximate=False)
        self.fc2 = nn.Dense(hidden_width, projected_width or width)
        self.skip_projection = nn.Dense(width, projected_width, has_bias=False) if projected_width else None

    def construct(self, x, indices, mask):
        windows = self.norm1(x)
        if self.shifted:
            windows = shift_windows(windows, WINDOW // 2)
        attended = self.attn(partition(windows), indices, mask if self.shifted else None)
        spatial = unpartition(attended, x.shape)
        if self.shifted:
            spatial = shift_windows(spatial, -WINDOW // 2)
        x = x + spatial
        skip = x if self.skip_projection is None else self.skip_projection(x)
        return skip + self.fc2(self.act(self.fc1(self.norm2(x))))


class DenseGroup(nn.Cell):
    def __init__(self, mlp_widths=DEFAULT_MLP_WIDTHS, fold_projections=False):
        super().__init__()
        widths = (180, 212, 244, 276, 308)
        self.blocks = nn.CellList([
            SwinBlock(w, 6 - w % 6, 2 if i < 3 else 1, i % 2 == 1, hidden_width=mlp_widths[i],
                      projected_width=(180 if i == 4 else 32) if fold_projections else None)
            for i, w in enumerate(widths)
        ])
        self.adjust = None if fold_projections else nn.CellList([
            nn.Conv2d(w, 180 if i == 4 else 32, 1, has_bias=True)
            for i, w in enumerate(widths)
        ])
        self.act = nn.LeakyReLU(alpha=0.2)

    def construct(self, x, indices, mask):
        features = x
        y = x
        for i, block in enumerate(self.blocks):
            y = block(features, indices, mask)
            if self.adjust is not None:
                y = self.adjust[i](y.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
            if i < 4:
                features = ops.concat((features, self.act(y)), axis=-1)
        return x + 0.2 * y


def conv3(inputs, outputs):
    return nn.Conv2d(inputs, outputs, 3, pad_mode="pad", padding=1, has_bias=True)


class DRCTLarge(nn.Cell):
    """Window-16 x4 network. The released DRCT-L checkpoint uses 12 groups."""

    def __init__(self, groups=12, mlp_widths=DEFAULT_MLP_WIDTHS, fold_projections=False):
        super().__init__()
        if not 1 <= groups <= 12:
            raise ValueError("DRCT group count must be between 1 and 12")
        if len(mlp_widths) != 5 or any(w <= 0 for w in mlp_widths):
            raise ValueError("supply five positive MLP hidden widths")
        self.mean = ms.Tensor(np.array([0.4488, 0.4371, 0.4040], np.float32).reshape(1, 3, 1, 1))
        self.indices = ms.Tensor(relative_indices())
        self.conv_first = conv3(3, 180)
        self.patch_norm = nn.LayerNorm((180,), epsilon=1e-5)
        self.layers = nn.CellList([DenseGroup(mlp_widths, fold_projections) for _ in range(groups)])
        self.norm = nn.LayerNorm((180,), epsilon=1e-5)
        self.conv_after_body = conv3(180, 180)
        self.conv_before_upsample = nn.SequentialCell(conv3(180, 64), nn.LeakyReLU(alpha=0.01))
        self.upsample = nn.SequentialCell(conv3(64, 256), nn.PixelShuffle(2),
                                          conv3(64, 256), nn.PixelShuffle(2))
        self.conv_last = conv3(64, 3)

    def construct(self, image, mask):
        shallow = self.conv_first(image - self.mean)
        x = self.patch_norm(shallow.transpose(0, 2, 3, 1))
        for layer in self.layers:
            x = layer(x, self.indices, mask)
        x = self.norm(x).transpose(0, 3, 1, 2)
        x = self.conv_after_body(x) + shallow
        return self.conv_last(self.upsample(self.conv_before_upsample(x))) + self.mean


def reflect_pad_rgb(rgb):
    """Match the official validation pipeline's right/bottom, edge-exclusive reflection."""
    h, w = rgb.shape[:2]
    return np.pad(rgb, ((0, (-h) % WINDOW), (0, (-w) % WINDOW), (0, 0)), mode="reflect")


def predict_drct_float(model, rgb):
    h, w = rgb.shape[:2]
    padded = reflect_pad_rgb(rgb)
    image = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    mask = ms.Tensor(shifted_mask(*padded.shape[:2]))
    sr = model(ms.Tensor(image), mask).asnumpy()[0, :, :4*h, :4*w].transpose(1, 2, 0)
    if not np.isfinite(sr).all():
        raise ValueError("Nonfinite DRCT-L output")
    return sr


def predict_drct(model, rgb):
    from PIL import Image

    sr = predict_drct_float(model, rgb)
    return Image.fromarray(np.rint(np.clip(sr, 0, 1) * 255).astype(np.uint8))
