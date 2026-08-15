from dataclasses import dataclass
from typing import Protocol, TypeVar

from torch import device
from torch.utils.data import DataLoader

BatchT = TypeVar("BatchT")


@dataclass(frozen=True, slots=True)
class TrainStepResult:
    batch_size: int
    metrics: dict[str, float]


class TrainStep[BatchT](Protocol):
    def __call__(self, batch: BatchT, device: device) -> TrainStepResult: ...


class ValidateStep[BatchT](Protocol):
    def __call__(self, batch: BatchT, device: device) -> TrainStepResult: ...


def train_one_epoch[BatchT](
    data_loader: DataLoader[BatchT], train_step: TrainStep[BatchT], device: device
) -> dict[str, float]:
    totals: dict[str, float] = {}
    total_samples = 0

    for batch in data_loader:
        result = train_step(batch, device)
        total_samples += result.batch_size

        for name, value in result.metrics.items():
            totals[name] = totals.get(name, 0.0) + value * result.batch_size

    if total_samples == 0:
        raise ValueError("Cannot train on an empty DataLoader")

    return {name: total / total_samples for name, total in totals.items()}


def evaluate_one_epoch[BatchT](
    data_loader: DataLoader[BatchT],
    eval_step: ValidateStep[BatchT],
    device: device,
) -> dict[str, float] | None: ...
