from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms.v2 as T
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset

from latent.models.autoencoder import ConvolutionalAutoEncoder, DenseAutoEncoder
from latent.models.autoencoder.trainer import (
    AutoEncoderTrainStep,
    autoencoder_batch,
    encode_dataset,
    flattened_autoencoder_batch,
)
from latent.training.protocol import train_one_epoch
from latent.utils.noise import GaussianNoise

type FashionSample = tuple[Tensor, int]
type FashionBatch = tuple[Tensor, Tensor]


def download_and_split_data(
    root: Path = Path("data"),
) -> tuple[Subset[FashionSample], Subset[FashionSample], Dataset[FashionSample]]:
    transform = T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
        ]
    )

    train_and_valid_data = torchvision.datasets.FashionMNIST(
        root=root,
        train=True,
        download=True,
        transform=transform,
    )

    test_data = torchvision.datasets.FashionMNIST(
        root=root,
        train=False,
        download=True,
        transform=transform,
    )

    splits = torch.utils.data.random_split(
        train_and_valid_data,
        [55_000, 5_000],
        generator=torch.Generator().manual_seed(42),
    )

    train_data = cast(Subset[FashionSample], splits[0])
    valid_data = cast(Subset[FashionSample], splits[1])
    test_data_typed = cast(Dataset[FashionSample], test_data)

    return train_data, valid_data, test_data_typed


def plot_latent_space(
    z: Tensor,
    labels: Tensor,
    title: str,
) -> None:
    z = z.numpy()
    labels = labels.numpy()

    scatter = plt.scatter(
        z[:, 0],
        z[:, 1],
        c=labels,
        s=5,
    )

    plt.xlabel("Latent dimension 1")
    plt.ylabel("Latent dimension 2")
    plt.title(title)
    plt.colorbar(scatter)

    # plt.show()
    plt.savefig(f"{title}.png")


if __name__ == "__main__":
    train_data, valid_data, test_data = download_and_split_data()

    train_loader = cast(
        DataLoader[FashionBatch],
        DataLoader(
            train_data,
            batch_size=256,
            shuffle=True,
        ),
    )

    valid_loader = cast(
        DataLoader[FashionBatch],
        DataLoader(
            valid_data,
            batch_size=256,
        ),
    )

    test_loader = cast(
        DataLoader[FashionBatch],
        DataLoader(
            test_data,
            batch_size=256,
        ),
    )

    dense = DenseAutoEncoder(
        input_size=28 * 28,
        latent_size=2,
        hidden_sizes=(256, 64),
    )

    dense_denoising = DenseAutoEncoder(
        input_size=28 * 28,
        latent_size=2,
        hidden_sizes=(256, 64),
        noiser=GaussianNoise(std=0.2),
    )

    convolutional = ConvolutionalAutoEncoder(
        input_shape=(1, 28, 28), hidden_channels=(16, 32), latent_size=2
    )

    convolutional_denoising = ConvolutionalAutoEncoder(
        input_shape=(1, 28, 28),
        hidden_channels=(16, 32),
        latent_size=2,
        noiser=GaussianNoise(std=0.2),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiments = {
        "Dense": (
            dense,
            flattened_autoencoder_batch,
        ),
        "Dense + Denoising": (
            dense_denoising,
            flattened_autoencoder_batch,
        ),
        "Convolutional": (
            convolutional,
            autoencoder_batch,
        ),
        "Convolutional + Denoising": (
            convolutional_denoising,
            autoencoder_batch,
        ),
    }

    for name, (model, batch_fn) in experiments.items():
        model = model.to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=1e-3,
        )

        loss_fn = nn.MSELoss()

        train_step = AutoEncoderTrainStep(
            model=model,
            optimizer=optimizer,
            loss_fn=loss_fn,
            batch_fn=batch_fn,
        )

        for epoch in range(10):
            metrics = train_one_epoch(
                train_loader,
                train_step,
                device,
            )

            print(f"{name} - Epoch {epoch + 1:02d} | loss = {metrics['loss']:.5f}")

        z, labels = encode_dataset(
            model=model,
            data_loader=test_loader,
            batch_fn=batch_fn,
            device=device,
        )

        if labels is None:
            raise RuntimeError("FashionMNIST encoding did not return labels.")

        plot_latent_space(
            z,
            labels,
            name,
        )
