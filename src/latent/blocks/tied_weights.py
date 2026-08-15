import weakref
from typing import override

from torch import Tensor, nn


class TiedLinear(nn.Module):
    def __init__(self, tied_to: nn.Linear, bias: bool = True) -> None:
        super().__init__()

        self._tied_to = weakref.ref(tied_to)

        if bias:
            self.bias = nn.Parameter(tied_to.weight.new_zeros(tied_to.in_features))
        else:
            self.register_parameter("bias", None)

    @override
    def forward(self, x: Tensor) -> Tensor:
        tied_to = self._tied_to()
        if tied_to is None:
            raise RuntimeError("Tied encoder layer no longer exists")

        return nn.functional.linear(x, tied_to.weight.T, self.bias)


class TiedConvTranspose2d(nn.Module):
    def __init__(
        self,
        encoder_layer: nn.Conv2d,
        *,
        stride: tuple[int, int],
        padding: tuple[int, int],
        output_padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()

        self._encoder_layer = weakref.ref(encoder_layer)

        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups

        if bias:
            self.bias = nn.Parameter(encoder_layer.weight.new_zeros(encoder_layer.in_channels))
        else:
            self.register_parameter("bias", None)

    @override
    def forward(self, x: Tensor) -> Tensor:
        encoder_layer = self._encoder_layer()

        if encoder_layer is None:
            raise RuntimeError("The tied encoder layer no longer exists.")

        return nn.functional.conv_transpose2d(
            x,
            encoder_layer.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=self.groups,
            dilation=self.dilation,
        )
