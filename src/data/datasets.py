"""Dataset loading utilities for AFL experiments."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import CIFAR10, CIFAR100


def limit_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    """Return a deterministic prefix subset when max_samples is provided."""

    if max_samples is None:
        return dataset
    if max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")
    return Subset(dataset, range(min(max_samples, len(dataset))))


def load_cifar(
    name: str,
    root: str | Path,
    train: bool,
    transform,
    download: bool,
    max_samples: int | None = None,
) -> Dataset:
    """Load a CIFAR dataset and optionally cap the sample count."""

    normalized = name.lower().replace("_", "-")
    if normalized == "cifar-10":
        dataset_cls = CIFAR10
    elif normalized == "cifar-100":
        dataset_cls = CIFAR100
    else:
        raise ValueError(f"unsupported CIFAR dataset {name!r}")

    dataset = dataset_cls(root=str(root), train=train, transform=transform, download=download)
    return limit_dataset(dataset, max_samples)


def load_cifar10(
    root: str | Path,
    train: bool,
    transform,
    download: bool,
    max_samples: int | None = None,
) -> Dataset:
    """Load CIFAR-10 and optionally cap the sample count."""

    return load_cifar("cifar-10", root, train, transform, download, max_samples)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    """Create a deterministic evaluation DataLoader."""

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
