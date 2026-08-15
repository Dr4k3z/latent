from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from latent.models.autoencoder.model import AutoEncoder
from latent.training.protocols import TrainStepResult
from latent.training.regularization import LatentRegularizer


@dataclass(frozen=True, slots=True)
class AutoEncoderBatch:
    input: Tensor
    target: Tensor
    labels: Tensor | None = None


def autoencoder_batch(
    batch: tuple[Tensor, Tensor],
) -> AutoEncoderBatch:
    x, labels = batch

    return AutoEncoderBatch(
        input=x,
        target=x,
        labels=labels,
    )


def flattened_autoencoder_batch(
    batch: tuple[Tensor, Tensor],
) -> AutoEncoderBatch:
    x, labels = batch
    x = x.flatten(start_dim=1)

    return AutoEncoderBatch(
        input=x,
        target=x,
        labels=labels,
    )


class AutoEncoderTrainStep[BatchT]:
    def __init__(
        self,
        model: AutoEncoder,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        batch_fn: Callable[
            [BatchT],
            AutoEncoderBatch,
        ],
        regularizers: Sequence[LatentRegularizer] = (),
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.batch_fn = batch_fn
        self.regularizers = regularizers

    def __call__(
        self,
        batch: BatchT,
        device: torch.device,
    ) -> TrainStepResult:
        self.model.train()

        prepared = self.batch_fn(batch)

        x = prepared.input.to(device)
        target = prepared.target.to(device)

        self.optimizer.zero_grad(set_to_none=True)

        corrupted = self.model.noiser(x)
        assert isinstance(corrupted, Tensor)

        latent = self.model.encode(corrupted)
        reconstruction = self.model.decode(latent)

        reconstruction_loss = self.loss_fn(
            reconstruction,
            target,
        )

        regularization_loss = torch.zeros(
            (),
            device=device,
        )

        for regularizer in self.regularizers:
            regularization_loss = regularization_loss + regularizer(latent)

        loss = reconstruction_loss + regularization_loss

        loss.backward()
        self.optimizer.step()

        return TrainStepResult(
            batch_size=x.size(0),
            metrics={
                "loss": float(loss.item()),
                "reconstruction_loss": float(reconstruction_loss.item()),
                "regularization_loss": float(regularization_loss.item()),
            },
        )


@torch.no_grad()
def encode_dataset[BatchT](
    model: AutoEncoder,
    data_loader: Iterable[BatchT],
    batch_fn: Callable[[BatchT], AutoEncoderBatch],
    device: torch.device,
) -> tuple[Tensor, Tensor | None]:
    model.eval()

    latents: list[Tensor] = []
    labels: list[Tensor] = []

    for batch in data_loader:
        prepared_batch = batch_fn(batch)

        x = prepared_batch.input.to(device)

        z = model.encode(x)

        latents.append(z.cpu())

        if prepared_batch.labels is not None:
            labels.append(prepared_batch.labels.cpu())

    if not latents:
        raise ValueError("Cannot encode an empty dataset.")

    encoded = torch.cat(latents)

    if not labels:
        return encoded, None

    return encoded, torch.cat(labels)
