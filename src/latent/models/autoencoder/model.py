from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from itertools import pairwise
from math import prod
from typing import override

from torch import Tensor, nn

from latent.blocks import TiedConvTranspose2d, TiedLinear
from latent.utils.convolution import ConvConfig, compute_output_padding, compute_output_size


class AutoEncoder(nn.Module, ABC):
    @abstractmethod
    def __init__(
        self, encoder: nn.Module, decoder: nn.Module, noiser: nn.Module | None = None
    ) -> None:
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.noiser = noiser or nn.Identity()

    def encode(self, x: Tensor) -> Tensor:
        z = self.encoder(x)
        assert isinstance(z, Tensor)
        return z

    def decode(self, x: Tensor) -> Tensor:
        z = self.decoder(x)
        assert isinstance(z, Tensor)
        return z

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = self.noiser(x)
        y = self.encode(x)
        return self.decode(y)


class DenseAutoEncoder(AutoEncoder):
    def __init__(
        self,
        input_size: int,
        latent_size: int,
        hidden_sizes: Sequence[int] = (),
        activation: type[nn.Module] = nn.ReLU,
        dropout: float = 0.0,
        noiser: nn.Module | None = None,
        tied_weights: bool = False,
    ) -> None:
        self._validate_arguments(
            input_size=input_size,
            latent_size=latent_size,
            hidden_sizes=hidden_sizes,
            dropout=dropout,
        )

        sizes = (input_size, *hidden_sizes, latent_size)

        encoder, encoder_layers = self._build_encoder(
            sizes=sizes,
            activation=activation,
            dropout=dropout,
        )

        decoder = self._build_decoder(
            encoder_layers=encoder_layers,
            activation=activation,
            dropout=dropout,
            tied_weights=tied_weights,
        )

        super().__init__(
            encoder=encoder,
            decoder=decoder,
            noiser=noiser,
        )

    @staticmethod
    def _build_encoder(
        sizes: Sequence[int],
        activation: type[nn.Module],
        dropout: float,
    ) -> tuple[nn.Sequential, list[nn.Linear]]:
        layers: list[nn.Module] = []
        linear_layers: list[nn.Linear] = []

        connections = tuple(pairwise(sizes))

        for idx, (in_features, out_features) in enumerate(connections):
            linear = nn.Linear(in_features, out_features)

            layers.append(linear)
            linear_layers.append(linear)

            is_last = idx == len(connections) - 1

            if not is_last:
                layers.append(activation())

                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

        return nn.Sequential(*layers), linear_layers

    @staticmethod
    def _build_decoder(
        encoder_layers: Sequence[nn.Linear],
        activation: type[nn.Module],
        dropout: float,
        tied_weights: bool,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []

        reversed_layers = tuple(reversed(encoder_layers))

        for idx, encoder_layer in enumerate(reversed_layers):
            if tied_weights:
                decoder_layer: nn.Module = TiedLinear(encoder_layer)
            else:
                decoder_layer = nn.Linear(
                    encoder_layer.out_features,
                    encoder_layer.in_features,
                )

            layers.append(decoder_layer)

            is_last = idx == len(reversed_layers) - 1

            if not is_last:
                layers.append(activation())

                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

        return nn.Sequential(*layers)

    @staticmethod
    def _validate_arguments(
        input_size: int,
        latent_size: int,
        hidden_sizes: Sequence[int],
        dropout: float,
    ) -> None:
        if input_size <= 0:
            raise ValueError("input_size must be positive.")

        if latent_size <= 0:
            raise ValueError("latent_size must be positive.")

        if any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain only positive values.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must satisfy 0 <= dropout < 1.")


class ConvolutionalAutoEncoder(AutoEncoder):
    def __init__(
        self,
        input_shape: tuple[int, int, int],
        hidden_channels: Sequence[int],
        latent_size: int | None = None,
        config: ConvConfig | None = None,
        activation: type[nn.Module] = nn.ReLU,
        noiser: nn.Module | None = None,
        tied_weights: bool = False,
    ) -> None:
        config = config or ConvConfig()

        self._validate_arguments(
            input_shape=input_shape,
            hidden_channels=hidden_channels,
            latent_size=latent_size,
        )

        (
            feature_encoder,
            convolutional_layers,
            spatial_shapes,
        ) = self._build_feature_encoder(
            input_shape=input_shape,
            hidden_channels=hidden_channels,
            config=config,
            activation=activation,
        )

        feature_shape = (
            hidden_channels[-1],
            *spatial_shapes[-1],
        )

        encoder_bottleneck, decoder_bottleneck = self._build_bottleneck(
            feature_shape=feature_shape,
            latent_size=latent_size,
            activation=activation,
            tied_weights=tied_weights,
        )

        feature_decoder = self._build_feature_decoder(
            encoder_layers=convolutional_layers,
            spatial_shapes=spatial_shapes,
            config=config,
            activation=activation,
            tied_weights=tied_weights,
        )

        encoder = nn.Sequential(
            feature_encoder,
            encoder_bottleneck,
        )

        decoder = nn.Sequential(
            decoder_bottleneck,
            feature_decoder,
        )

        super().__init__(
            encoder=encoder,
            decoder=decoder,
            noiser=noiser,
        )

    @staticmethod
    def _build_feature_encoder(
        input_shape: tuple[int, int, int],
        hidden_channels: Sequence[int],
        config: ConvConfig,
        activation: type[nn.Module],
    ) -> tuple[
        nn.Sequential,
        list[nn.Conv2d],
        list[tuple[int, int]],
    ]:
        input_channels, height, width = input_shape

        channels = (
            input_channels,
            *hidden_channels,
        )

        layers: list[nn.Module] = []
        convolutional_layers: list[nn.Conv2d] = []
        spatial_shapes = [(height, width)]

        connections = tuple(pairwise(channels))

        for idx, (in_channels, out_channels) in enumerate(connections):
            convolution = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=config.kernel_size,
                stride=config.stride,
                padding=config.padding,
                dilation=config.dilation,
                groups=config.groups,
            )

            layers.append(convolution)
            convolutional_layers.append(convolution)

            height = compute_output_size(
                size=height,
                kernel_size=config.kernel_size[0],
                stride=config.stride[0],
                padding=config.padding[0],
                dilation=config.dilation[0],
            )

            width = compute_output_size(
                size=width,
                kernel_size=config.kernel_size[1],
                stride=config.stride[1],
                padding=config.padding[1],
                dilation=config.dilation[1],
            )

            spatial_shapes.append((height, width))

            is_last = idx == len(connections) - 1

            if not is_last:
                layers.append(activation())

        return (
            nn.Sequential(*layers),
            convolutional_layers,
            spatial_shapes,
        )

    @staticmethod
    def _build_bottleneck(
        feature_shape: tuple[int, int, int],
        latent_size: int | None,
        activation: type[nn.Module],
        tied_weights: bool,
    ) -> tuple[nn.Module, nn.Module]:
        if latent_size is None:
            return nn.Identity(), nn.Identity()

        flattened_size = prod(feature_shape)

        latent_projection = nn.Linear(
            flattened_size,
            latent_size,
        )

        encoder_bottleneck = nn.Sequential(
            nn.Flatten(),
            latent_projection,
        )

        if tied_weights:
            reconstruction_projection: nn.Module = TiedLinear(latent_projection)
        else:
            reconstruction_projection = nn.Linear(
                latent_size,
                flattened_size,
            )

        decoder_bottleneck = nn.Sequential(
            reconstruction_projection,
            activation(),
            nn.Unflatten(
                dim=1,
                unflattened_size=feature_shape,
            ),
        )

        return encoder_bottleneck, decoder_bottleneck

    @staticmethod
    def _build_feature_decoder(
        encoder_layers: Sequence[nn.Conv2d],
        spatial_shapes: Sequence[tuple[int, int]],
        config: ConvConfig,
        activation: type[nn.Module],
        tied_weights: bool,
    ) -> nn.Sequential:
        layers: list[nn.Module] = []

        indexed_layers = tuple(enumerate(encoder_layers))

        for decoder_idx, (encoder_idx, encoder_layer) in enumerate(reversed(indexed_layers)):
            encoded_shape = spatial_shapes[encoder_idx + 1]
            target_shape = spatial_shapes[encoder_idx]

            output_padding = compute_output_padding(
                encoded_shape=encoded_shape,
                target_shape=target_shape,
                config=config,
            )

            if tied_weights:
                decoder_layer: nn.Module = TiedConvTranspose2d(
                    encoder_layer,
                    stride=config.stride,
                    padding=config.padding,
                    output_padding=output_padding,
                    dilation=config.dilation,
                    groups=config.groups,
                )
            else:
                decoder_layer = nn.ConvTranspose2d(
                    in_channels=encoder_layer.out_channels,
                    out_channels=encoder_layer.in_channels,
                    kernel_size=config.kernel_size,
                    stride=config.stride,
                    padding=config.padding,
                    output_padding=output_padding,
                    groups=config.groups,
                    dilation=config.dilation,
                )

            layers.append(decoder_layer)

            is_last = decoder_idx == len(encoder_layers) - 1

            if not is_last:
                layers.append(activation())

        return nn.Sequential(*layers)

    @staticmethod
    def _validate_arguments(
        input_shape: tuple[int, int, int],
        hidden_channels: Sequence[int],
        latent_size: int | None,
    ) -> None:
        if any(size <= 0 for size in input_shape):
            raise ValueError("input_shape must contain only positive values.")

        if not hidden_channels:
            raise ValueError("hidden_channels must contain at least one channel size.")

        if any(channels <= 0 for channels in hidden_channels):
            raise ValueError("hidden_channels must contain only positive values.")

        if latent_size is not None and latent_size <= 0:
            raise ValueError("latent_size must be positive when specified.")
