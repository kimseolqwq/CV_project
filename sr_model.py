"""Compact MindSpore residual network for RGB x4 super-resolution."""
from mindspore import nn, ops


def conv(inputs, outputs):
    return nn.Conv2d(inputs, outputs, 3, pad_mode="pad", padding=1, has_bias=True)


class ResidualBlock(nn.Cell):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.SequentialCell(conv(width, width), nn.ReLU(), conv(width, width))

    def construct(self, x):
        return x + self.layers(x)


class CompactSR(nn.Cell):
    def __init__(self):
        super().__init__()
        width = 64
        self.head = conv(3, width)
        self.blocks = nn.SequentialCell([ResidualBlock(width) for _ in range(8)])
        self.tail = conv(width, width)
        self.up = nn.SequentialCell(conv(width, width * 4), nn.PixelShuffle(2),
                                    conv(width, width * 4), nn.PixelShuffle(2),
                                    conv(width, 3))

    def construct(self, x):
        features = self.head(x)
        return self.up(features + self.tail(self.blocks(features)))


class FusionSR(CompactSR):
    """Fuse the outputs of residual blocks 2, 4, 6 and 8 at LR resolution."""

    def __init__(self):
        super().__init__()
        self.projections = nn.CellList([
            nn.Conv2d(64, 16, 1, has_bias=True) for _ in range(4)
        ])

    def construct(self, x):
        features = self.head(x)
        current = features
        stages = []
        for i, project in enumerate(self.projections):
            current = self.blocks[2 * i](current)
            current = self.blocks[2 * i + 1](current)
            stages.append(project(current))
        return self.up(features + self.tail(ops.concat(stages, axis=1)))


class CapacityControlSR(CompactSR):
    """Match fusion's 4,160 extra parameters using only the eighth block's output."""

    def __init__(self):
        super().__init__()
        self.channel_mix = nn.Conv2d(64, 64, 1, has_bias=True)

    def construct(self, x):
        features = self.head(x)
        final = self.channel_mix(self.blocks(features))
        return self.up(features + self.tail(final))


MODELS = {"baseline": CompactSR, "fusion": FusionSR, "capacity-control": CapacityControlSR}
