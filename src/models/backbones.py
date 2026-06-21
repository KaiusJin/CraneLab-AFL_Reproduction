"""Frozen backbone constructors."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def get_device(prefer: str = "auto") -> torch.device:
    """Select a torch device, defaulting to CPU when accelerators are unavailable."""

    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if prefer != "auto":
        raise ValueError(f"requested device {prefer!r} is not available")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_resnet18_feature_extractor(
    pretrained: bool = True,
) -> tuple[nn.Module, object]:
    """Build a frozen ResNet-18 feature extractor and matching transforms."""

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    transform = weights.transforms() if weights is not None else ResNet18_Weights.DEFAULT.transforms()
    return model, transform
