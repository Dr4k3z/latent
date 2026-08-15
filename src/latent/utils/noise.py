from typing import override

import torch
from torch import Tensor, nn


class GaussianNoise(nn.Module):
    def __init__(self, std: float) -> None:
        super().__init__()

        self.std = std

    @override
    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x

        return x + self.std * torch.randn_like(x)
