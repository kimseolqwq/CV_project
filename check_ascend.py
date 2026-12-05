"""Run in the course MindSpore image: python check_ascend.py"""
import platform

import mindspore as ms
import numpy as np
from mindspore import nn


def main():
    print("Python", platform.python_version(), "MindSpore", ms.__version__, flush=True)
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    ms.set_seed(13)
    rng = np.random.default_rng(13)
    low_res = rng.random((1, 3, 16, 16)).astype(np.float32)
    inputs = ms.Tensor(low_res)
    # A deterministic target tests the training path without downloading data.
    target = ms.Tensor(low_res.repeat(4, axis=2).repeat(4, axis=3))
    model = nn.SequentialCell(nn.Conv2d(3, 48, 3, pad_mode="pad", padding=1,
                                         has_bias=True), nn.PixelShuffle(4))
    model.set_train()
    loss_fn = nn.L1Loss()
    optimizer = nn.Adam(model.trainable_params(), learning_rate=0.001)

    def forward(x, y):
        return loss_fn(model(x), y)

    grad_fn = ms.value_and_grad(forward, None, optimizer.parameters)
    before = model.trainable_params()[0].asnumpy().copy()
    initial_loss, grads = grad_fn(inputs, target)
    optimizer(grads)
    output = model(inputs)
    final_loss = float(loss_fn(output, target).asnumpy())
    initial_loss = float(initial_loss.asnumpy())
    after = model.trainable_params()[0].asnumpy()
    if (output.shape != target.shape or
            not np.isfinite([initial_loss, final_loss]).all() or
            not np.isfinite(after).all() or np.array_equal(before, after)):
        raise RuntimeError("Unexpected output shape, non-finite values or unchanged weights")
    print(f"PASS: device={ms.get_context('device_target')} shape={output.shape} "
          f"loss_before={initial_loss:.6f} loss_after={final_loss:.6f} weights_updated=True")


if __name__ == "__main__":
    main()
