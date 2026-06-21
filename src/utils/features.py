"""Feature extraction and persistence helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.inference_mode()
def extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features and integer labels from a DataLoader."""

    model = model.to(device)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for images, target in loader:
        images = images.to(device, non_blocking=True)
        output = model(images).detach().cpu().numpy().astype(np.float64, copy=False)
        features.append(output)
        labels.append(target.numpy().astype(np.int64, copy=False))

    return np.concatenate(features, axis=0), np.concatenate(labels, axis=0)


def save_feature_cache(
    path: str | Path,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    metadata: dict[str, object],
) -> None:
    """Save extracted features and labels."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        metadata=np.array(metadata, dtype=object),
    )


def load_feature_cache(path: str | Path) -> dict[str, np.ndarray]:
    """Load a saved feature cache."""

    data = np.load(Path(path), allow_pickle=True)
    return {key: data[key] for key in data.files}
