"""Client-side analytic training for AFL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClientResult:
    """The two matrices sent from one AFL client to the server."""

    weight_r: np.ndarray
    covariance_r: np.ndarray
    num_samples: int


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """Convert integer labels into a one-hot label matrix."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array")
    if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError("labels contain class indices outside [0, num_classes)")

    y = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    y[np.arange(labels.shape[0]), labels] = 1.0
    return y


def local_ridge_solution(
    features: np.ndarray,
    labels_one_hot: np.ndarray,
    gamma: float,
) -> ClientResult:
    """Compute the regularized local analytic classifier for one client."""

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels_one_hot, dtype=np.float64)

    if x.ndim != 2:
        raise ValueError("features must be a 2D matrix")
    if y.ndim != 2:
        raise ValueError("labels_one_hot must be a 2D matrix")
    if x.shape[0] != y.shape[0]:
        raise ValueError("features and labels must contain the same sample count")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if x.shape[0] == 0:
        raise ValueError("empty clients are not supported in the core AFL solve")

    feature_dim = x.shape[1]
    covariance_r = x.T @ x + gamma * np.eye(feature_dim, dtype=np.float64)
    rhs = x.T @ y
    weight_r = np.linalg.solve(covariance_r, rhs)

    return ClientResult(
        weight_r=weight_r,
        covariance_r=covariance_r,
        num_samples=x.shape[0],
    )
