"""Verify AFL aggregation on synthetic full-rank data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afl import (  # noqa: E402
    aa_law_aggregate,
    centralized_solution,
    local_ridge_solution,
    one_hot,
    relative_frobenius_error,
    sufficient_statistics_aggregate,
)


def make_full_rank_features(
    rng: np.random.Generator,
    num_samples: int,
    feature_dim: int,
) -> np.ndarray:
    """Create a random feature matrix with full column rank."""

    if num_samples < feature_dim:
        raise ValueError("num_samples must be at least feature_dim for this verification")

    for _ in range(100):
        x = rng.normal(size=(num_samples, feature_dim))
        if np.linalg.matrix_rank(x) == feature_dim:
            return x
    raise RuntimeError("failed to generate a full-rank feature matrix")


def split_indices(num_samples: int, num_clients: int) -> list[np.ndarray]:
    """Split sample indices into non-empty contiguous client partitions."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if num_clients > num_samples:
        raise ValueError("num_clients cannot exceed num_samples")
    return [part for part in np.array_split(np.arange(num_samples), num_clients) if part.size]


def run(args: argparse.Namespace) -> dict[str, float | int]:
    rng = np.random.default_rng(args.seed)
    x = make_full_rank_features(rng, args.num_samples, args.feature_dim)
    labels = rng.integers(0, args.num_classes, size=args.num_samples)
    y = one_hot(labels, args.num_classes)

    clients = []
    for indices in split_indices(args.num_samples, args.num_clients):
        clients.append(local_ridge_solution(x[indices], y[indices], args.gamma))

    w_central = centralized_solution(x, y)
    w_stats = sufficient_statistics_aggregate(clients, args.gamma)
    w_aa = aa_law_aggregate(clients, args.gamma)

    stats_abs, stats_rel = relative_frobenius_error(w_stats, w_central)
    aa_abs, aa_rel = relative_frobenius_error(w_aa, w_central)
    aa_stats_abs, aa_stats_rel = relative_frobenius_error(w_aa, w_stats)

    return {
        "seed": args.seed,
        "num_samples": args.num_samples,
        "feature_dim": args.feature_dim,
        "num_classes": args.num_classes,
        "num_clients": args.num_clients,
        "gamma": args.gamma,
        "stats_vs_central_abs": stats_abs,
        "stats_vs_central_rel": stats_rel,
        "aa_vs_central_abs": aa_abs,
        "aa_vs_central_rel": aa_rel,
        "aa_vs_stats_abs": aa_stats_abs,
        "aa_vs_stats_rel": aa_stats_rel,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--feature-dim", type=int, default=32)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run(args)
    print(json.dumps(results, indent=2, sort_keys=True))

    if results["aa_vs_central_rel"] > args.tolerance:
        raise SystemExit(
            f"AA Law verification failed: relative error "
            f"{results['aa_vs_central_rel']:.3e} > {args.tolerance:.3e}"
        )
    if results["stats_vs_central_rel"] > args.tolerance:
        raise SystemExit(
            f"Sufficient-statistics verification failed: relative error "
            f"{results['stats_vs_central_rel']:.3e} > {args.tolerance:.3e}"
        )


if __name__ == "__main__":
    main()
