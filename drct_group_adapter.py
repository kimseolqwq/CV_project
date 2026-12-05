"""Deploy the group-four replacement without retaining the removed teacher weights."""
import argparse
from pathlib import Path

import mindspore as ms
from mindspore import nn

from drct_l import DRCTLarge


class Adapter(nn.Cell):
    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(180, 32, 1, has_bias=True)
        self.spatial = nn.Conv2d(32, 32, 3, pad_mode="pad", padding=1, group=32, has_bias=True)
        self.up = nn.Conv2d(32, 180, 1, has_bias=True, weight_init="zeros", bias_init="zeros")
        self.act = nn.LeakyReLU(0.2)

    def construct(self, features):
        z = self.act(self.down(features.transpose(0, 3, 1, 2)))
        z = z + self.act(self.spatial(z))
        return self.up(z).transpose(0, 2, 3, 1)


class DRCTGroupAdapter(DRCTLarge):
    def __init__(self):
        super().__init__(groups=11)
        self.adapter = Adapter()

    def construct(self, image, mask):
        shallow = self.conv_first(image - self.mean)
        x = self.patch_norm(shallow.transpose(0, 2, 3, 1))
        for index, layer in enumerate(self.layers):
            if index == 3:
                x = x + self.adapter(x)
            x = layer(x, self.indices, mask)
        body = self.conv_after_body(self.norm(x).transpose(0, 3, 1, 2)) + shallow
        return self.conv_last(self.upsample(self.conv_before_upsample(body))) + self.mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.output.exists() or a.output.suffix != ".ckpt":
        parser.error("supply a new .ckpt file")
    model = DRCTGroupAdapter()
    teacher = ms.load_checkpoint(str(a.teacher))
    adapter = ms.load_checkpoint(str(a.adapter))
    adapter = {k.removeprefix("adapter."): v for k, v in adapter.items()}
    if set(adapter) != {n.removeprefix("adapter.") for n, _ in model.parameters_and_names() if n.startswith("adapter.")}:
        raise ValueError("incomplete adapter weights")
    for name, target in model.parameters_and_names():
        if name.startswith("adapter."):
            source = adapter[name.removeprefix("adapter.")]
        elif name.startswith("layers."):
            _, index, rest = name.split(".", 2)
            original = int(index) + int(int(index) >= 3)
            source = teacher[f"layers.{original}.{rest}"]
        else:
            source = teacher[name]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(name)
        target.set_data(source.data)
    ms.save_checkpoint(model, str(a.output))


if __name__ == "__main__":
    main()
