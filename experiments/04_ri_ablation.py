"""Run RI/gamma ablation on cached features."""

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

from afl import aa_law_aggregate, centralized_solution, local_ridge_solution, one_hot  # noqa: E402
from data.partitions import dirichlet_partition, iid_partition, sharding_partition  # noqa: E402
from utils.features import load_feature_cache  # noqa: E402


def accuracy(features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    logits = features @ weights
    predictions = np.argmax(logits, axis=1)
    return float(np.mean(predictions == labels))


def build_partitions(args: argparse.Namespace, labels: np.ndarray) -> list[np.ndarray]:
    if args.partition == "iid":
        return iid_partition(len(labels), args.num_clients, args.seed)
    if args.partition == "dirichlet":
        return dirichlet_partition(labels, args.num_clients, args.alpha, args.seed)
    if args.partition == "sharding":
        return sharding_partition(labels, args.num_clients, args.shards_per_client, args.seed)
    raise ValueError(f"unsupported partition {args.partition!r}")


def run_one_gamma(
    gamma: float,
    train_features: np.ndarray,
    train_one_hot: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    partitions: list[np.ndarray],
    central_accuracy: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        clients = [
            local_ridge_solution(train_features[indices], train_one_hot[indices], gamma)
            for indices in partitions
        ]
        with_ri = aa_law_aggregate(clients, gamma, recover=True)
        without_ri = aa_law_aggregate(clients, gamma, recover=False)
    except Exception as error:
        return {
            "gamma": gamma,
            "status": "failed",
            "error": repr(error),
            "elapsed_seconds": time.perf_counter() - started,
        }

    with_ri_accuracy = accuracy(test_features, test_labels, with_ri)
    without_ri_accuracy = accuracy(test_features, test_labels, without_ri)
    return {
        "gamma": gamma,
        "status": "ok",
        "with_ri_accuracy": with_ri_accuracy,
        "without_ri_accuracy": without_ri_accuracy,
        "with_ri_delta_from_central": with_ri_accuracy - central_accuracy,
        "without_ri_delta_from_central": without_ri_accuracy - central_accuracy,
        "elapsed_seconds": time.perf_counter() - started,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="cache/features/cifar100_resnet18_full.npz")
    parser.add_argument("--num-clients", type=int, default=100)
    parser.add_argument("--partition", choices=["iid", "dirichlet", "sharding"], default="dirichlet")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--shards-per-client", type=int, default=5)
    parser.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.1, 1.0, 10.0, 100.0])
    parser.add_argument("--seed", type=int, default=7)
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
    partitions = build_partitions(args, train_labels)
    central_weights = centralized_solution(train_features, train_one_hot)
    central_accuracy = accuracy(test_features, test_labels, central_weights)

    results = {
        "features": args.features,
        "num_clients": args.num_clients,
        "partition": args.partition,
        "alpha": args.alpha if args.partition == "dirichlet" else None,
        "shards_per_client": args.shards_per_client if args.partition == "sharding" else None,
        "seed": args.seed,
        "central_accuracy": central_accuracy,
        "min_client_samples": int(min(len(part) for part in partitions)),
        "max_client_samples": int(max(len(part) for part in partitions)),
        "results": [
            run_one_gamma(
                gamma,
                train_features,
                train_one_hot,
                test_features,
                test_labels,
                partitions,
                central_accuracy,
            )
            for gamma in args.gammas
        ],
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
