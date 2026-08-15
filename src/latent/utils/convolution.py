from __future__ import annotations

from dataclasses import dataclass


def pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    return value


@dataclass(frozen=True, slots=True)
class ConvConfig:
    kernel_size: tuple[int, int] = (3, 3)
    stride: tuple[int, int] = (2, 2)
    padding: tuple[int, int] = (1, 1)
    dilation: tuple[int, int] = (1, 1)
    groups: int = 1

    @classmethod
    def create(
        cls,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 2,
        padding: int | tuple[int, int] = 1,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
    ) -> ConvConfig:
        return cls(
            kernel_size=pair(kernel_size),
            stride=pair(stride),
            padding=pair(padding),
            dilation=pair(dilation),
            groups=groups,
        )

    def __post_init__(self) -> None:
        if any(val <= 0 for val in self.kernel_size):
            raise ValueError("kernel_size must be positive.")

        if any(val <= 0 for val in self.stride):
            raise ValueError("stride must be positive.")

        if any(val < 0 for val in self.padding):
            raise ValueError("padding cannot be negative.")

        if any(val <= 0 for val in self.dilation):
            raise ValueError("dilation must be positive.")

        if self.groups <= 0:
            raise ValueError("groups must be positive.")


def compute_output_size(
    size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    return (size + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def transpose_output_padding(
    input_size: int,
    target_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
) -> int:
    base_size = (input_size - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1

    output_padding = target_size - base_size

    if not 0 <= output_padding < stride:
        raise ValueError(
            f"Cannot reconstruct size {target_size} from {input_size}: "
            f"required output_padding={output_padding}."
        )

    return output_padding


def compute_output_padding(
    encoded_shape: tuple[int, int],
    target_shape: tuple[int, int],
    config: ConvConfig,
) -> tuple[int, int]:
    return (
        transpose_output_padding(
            encoded_shape[0],
            target_shape[0],
            config.kernel_size[0],
            config.stride[0],
            config.padding[0],
            config.dilation[0],
        ),
        transpose_output_padding(
            encoded_shape[1],
            target_shape[1],
            config.kernel_size[1],
            config.stride[1],
            config.padding[1],
            config.dilation[1],
        ),
    )
