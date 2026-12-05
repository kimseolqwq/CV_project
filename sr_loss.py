"""L1 reconstruction loss with an optional per-channel Sobel gradient penalty."""
import mindspore as ms
from mindspore import nn, ops
import numpy as np


class PixelGradientLoss(nn.Cell):
    def __init__(self, gradient_weight):
        super().__init__()
        self.gradient_weight = gradient_weight
        self.pixel_loss = nn.L1Loss()
        horizontal = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32) / 8
        kernels = np.stack([horizontal, horizontal.T])[:, None, :, :]
        self.kernels = ms.Tensor(kernels)

    def construct(self, prediction, target):
        residual = prediction - target
        # Treat each color plane as a separate image and exclude its one-pixel border.
        planes = residual.reshape((-1, 1, residual.shape[-2], residual.shape[-1]))
        gradients = ops.conv2d(planes, self.kernels)
        return self.pixel_loss(prediction, target) + self.gradient_weight * ops.abs(gradients).mean()
