"""Server-side AFL aggregation and verification helpers."""

from __future__ import annotations

import numpy as np

from .local import ClientResult


def centralized_solution(features: np.ndarray, labels_one_hot: np.ndarray) -> np.ndarray:
    """Compute the centralized analytic least-squares classifier."""

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels_one_hot, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("features and labels_one_hot must both be 2D matrices")
    if x.shape[0] != y.shape[0]:
        raise ValueError("features and labels must contain the same sample count")

    return np.linalg.lstsq(x, y, rcond=None)[0]


def sufficient_statistics_aggregate(
    clients: list[ClientResult],
    gamma: float,
) -> np.ndarray:
    """Aggregate via summed sufficient statistics.

    This is a sanity-check implementation equivalent to centralized least
    squares when the global feature covariance is full rank.
    """

    if not clients:
        raise ValueError("at least one client is required")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")

    feature_dim, num_classes = clients[0].weight_r.shape
    covariance_sum = np.zeros((feature_dim, feature_dim), dtype=np.float64)
    rhs_sum = np.zeros((feature_dim, num_classes), dtype=np.float64)
    identity = np.eye(feature_dim, dtype=np.float64)

    for client in clients:
        _validate_client_shape(client, feature_dim, num_classes)
        covariance_sum += client.covariance_r - gamma * identity
        rhs_sum += client.covariance_r @ client.weight_r

    return np.linalg.lstsq(covariance_sum, rhs_sum, rcond=None)[0]


def aa_law_aggregate(
    clients: list[ClientResult],
    gamma: float,
    recover: bool = True,
) -> np.ndarray:
    """Aggregate regularized client solutions using AFL's AA Law.

    When recover is true, apply the RI recovery step from AFL Algorithm 1.
    When false, return the regularized aggregated classifier directly.
    """

    if not clients:
        raise ValueError("at least one client is required")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")

    feature_dim, num_classes = clients[0].weight_r.shape
    for client in clients:
        _validate_client_shape(client, feature_dim, num_classes)

    weight_r_agg = clients[0].weight_r.copy()
    covariance_r_agg = clients[0].covariance_r.copy()
    identity = np.eye(feature_dim, dtype=np.float64)

    for client in clients[1:]:
        covariance_r_next = covariance_r_agg + client.covariance_r

        left_adjust = np.linalg.solve(
            covariance_r_agg,
            client.covariance_r
            @ (identity - np.linalg.solve(covariance_r_next, client.covariance_r)),
        )
        client_adjust = np.linalg.solve(
            client.covariance_r,
            covariance_r_agg
            @ (identity - np.linalg.solve(covariance_r_next, covariance_r_agg)),
        )

        agg_weight = identity - left_adjust
        client_weight = identity - client_adjust
        weight_r_agg = agg_weight @ weight_r_agg + client_weight @ client.weight_r
        covariance_r_agg = covariance_r_next

    if not recover:
        return weight_r_agg

    covariance_unregularized = covariance_r_agg - len(clients) * gamma * identity
    return np.linalg.lstsq(
        covariance_unregularized,
        covariance_r_agg @ weight_r_agg,
        rcond=None,
    )[0]


def relative_frobenius_error(candidate: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """Return absolute and relative Frobenius errors."""

    abs_error = float(np.linalg.norm(candidate - reference, ord="fro"))
    denom = float(np.linalg.norm(reference, ord="fro"))
    rel_error = abs_error / denom if denom else abs_error
    return abs_error, rel_error


def _validate_client_shape(
    client: ClientResult,
    feature_dim: int,
    num_classes: int,
) -> None:
    if client.weight_r.shape != (feature_dim, num_classes):
        raise ValueError("all clients must share the same weight shape")
    if client.covariance_r.shape != (feature_dim, feature_dim):
        raise ValueError("all clients must share the same covariance shape")
