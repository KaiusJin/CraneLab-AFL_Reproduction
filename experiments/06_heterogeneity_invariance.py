"""Evaluate AFL invariance to different data heterogeneity levels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afl import (  # noqa: E402
    aa_law_aggregate,
    centralized_solution,
    local_ridge_solution,
    one_hot,
    relative_frobenius_error,
)
from data.partitions import dirichlet_partition, iid_partition  # noqa: E402
from utils.features import load_feature_cache  # noqa: E402


def accuracy(features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    logits = features @ weights
    predictions = np.argmax(logits, axis=1)
    return float(np.mean(predictions == labels))


def run_one_setting(
    setting: str,
    alpha: float | None,
    args: argparse.Namespace,
    train_features: np.ndarray,
    train_one_hot: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    central_weights: np.ndarray,
    central_accuracy: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    if setting == "iid":
        partitions = iid_partition(len(train_labels), args.num_clients, args.seed)
    elif setting == "dirichlet":
        if alpha is None:
            raise ValueError("alpha is required for Dirichlet partition")
        partitions = dirichlet_partition(train_labels, args.num_clients, alpha, args.seed)
    else:
        raise ValueError(f"unsupported setting {setting!r}")

    clients = [
        local_ridge_solution(train_features[indices], train_one_hot[indices], args.gamma)
        for indices in partitions
    ]
    weights = aa_law_aggregate(clients, args.gamma)
    abs_error, rel_error = relative_frobenius_error(weights, central_weights)

    return {
        "setting": setting,
        "alpha": alpha,
        "accuracy": accuracy(test_features, test_labels, weights),
        "central_accuracy": central_accuracy,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "min_client_samples": int(min(len(part) for part in partitions)),
        "max_client_samples": int(max(len(part) for part in partitions)),
        "elapsed_seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="cache/features/cifar100_resnet18_full.npz")
    parser.add_argument("--num-clients", type=int, default=100)
    parser.add_argument("--alphas", type=float, nargs="+", default=[1.0, 0.1, 0.01, 0.005])
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-iid", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = load_feature_cache(args.features)
    train_features = cache["train_features"]
    train_labels = cache["train_labels"]
    test_features = cache["test_features"]
    test_labels = cache["test_labels"]

    num_classes = int(max(train_labels.max(), test_labels.max()) + 1)
    train_one_hot = one_hot(train_labels, num_classes)
    central_weights = centralized_solution(train_features, train_one_hot)
    central_accuracy = accuracy(test_features, test_labels, central_weights)

    settings: list[tuple[str, float | None]] = []
    if not args.skip_iid:
        settings.append(("iid", None))
    settings.extend(("dirichlet", alpha) for alpha in args.alphas)

    results = {
        "features": args.features,
        "num_clients": args.num_clients,
        "gamma": args.gamma,
        "seed": args.seed,
        "central_accuracy": central_accuracy,
        "results": [
            run_one_setting(
                setting,
                alpha,
                args,
                train_features,
                train_one_hot,
                train_labels,
                test_features,
                test_labels,
                central_weights,
                central_accuracy,
            )
            for setting, alpha in settings
        ],
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
