"""MindSpore inference port of ByteDance RLFN_ntire x4 (Apache-2.0, copyright 2022 ByteDance).

Upstream revision bccfde91bf8b2de80789ec033a029e6f2a932330. The wrapper accepts
and returns the project's 0..1 units; the published convolutions operate on 0..255.
"""
from mindspore import nn, ops
import numpy as np
from PIL import Image

from train_div2k import batch_tensor


def conv(cin, cout, size=3, stride=1, pad=1):
    return nn.Conv2d(cin, cout, size, stride=stride, pad_mode="pad", padding=pad, has_bias=True)


class SpatialAttention(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = conv(46, 16, 1, pad=0)
        self.conv_f = conv(16, 16, 1, pad=0)
        self.conv2 = conv(16, 16, stride=2, pad=0)
        self.conv3 = conv(16, 16)
        self.conv4 = conv(16, 46, 1, pad=0)
        self.pool = nn.MaxPool2d(kernel_size=7, stride=3, pad_mode="valid")

    def construct(self, x):
        short = self.conv1(x)
        local = self.conv3(self.pool(self.conv2(short)))
        up = ops.interpolate(local, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * ops.sigmoid(self.conv4(up + self.conv_f(short)))


class LocalBlock(nn.Cell):
    def __init__(self):
        super().__init__()
        self.c1_r = conv(46, 48)
        self.c2_r = conv(48, 48)
        self.c3_r = conv(48, 46)
        self.c5 = conv(46, 46, 1, pad=0)
        self.esa = SpatialAttention()
        self.act = nn.LeakyReLU(alpha=0.05)

    def construct(self, x):
        features = self.act(self.c1_r(x))
        features = self.act(self.c2_r(features))
        features = self.act(self.c3_r(features))
        return self.esa(self.c5(x + features))


class RLFNNTIRE(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv_1 = conv(3, 46)
        self.block_1 = LocalBlock()
        self.block_2 = LocalBlock()
        self.block_3 = LocalBlock()
        self.block_4 = LocalBlock()
        self.conv_2 = conv(46, 46)
        self.upsampler = nn.SequentialCell(conv(46, 48), nn.PixelShuffle(4))

    def construct(self, x):
        head = self.conv_1(x * 255)
        features = self.block_2(self.block_1(head))
        features = self.block_4(self.block_3(features))
        return self.upsampler(self.conv_2(features) + head) / 255


def predict_rlfn(model, low):
    if min(low.shape[:2]) < 15:
        raise ValueError("RLFN_ntire requires at least 15 LR pixels on both axes")
    array = model(batch_tensor([low])).asnumpy()[0].transpose(1, 2, 0)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite RLFN reconstruction")
    return Image.fromarray(np.rint(255*np.clip(array, 0, 1)).astype(np.uint8))
