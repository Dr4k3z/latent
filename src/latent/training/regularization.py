from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor


class LatentRegularizer(Protocol):
    def __call__(self, latent: Tensor) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class L1Regularizer:
    weight: float

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative.")

    def __call__(self, latent: Tensor) -> Tensor:
        return self.weight * latent.abs().mean()


@dataclass(frozen=True, slots=True)
class KLRegularizer:
    target: float = 0.05
    weight: float = 1.0
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if not 0.0 < self.target < 1.0:
            raise ValueError("target must satisfy 0 < target < 1.")

        if self.weight < 0.0:
            raise ValueError("weight must be non-negative.")

        if self.eps <= 0.0:
            raise ValueError("eps must be positive.")

    def __call__(self, latent: Tensor) -> Tensor:
        rho_hat = latent.mean(dim=0)
        rho_hat = rho_hat.clamp(
            self.eps,
            1.0 - self.eps,
        )

        rho = torch.full_like(
            rho_hat,
            self.target,
        )

        kl = rho * torch.log(rho / rho_hat) + (1.0 - rho) * torch.log((1.0 - rho) / (1.0 - rho_hat))

        return self.weight * kl.mean()
