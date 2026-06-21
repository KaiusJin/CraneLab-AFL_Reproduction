"""Run AFL aggregation on cached features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="cache/features/cifar10_resnet18.npz")
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--partition", choices=["iid", "dirichlet", "sharding"], default="iid")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--shards-per-client", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--no-ri", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache = load_feature_cache(args.features)
    train_features = cache["train_features"]
    train_labels = cache["train_labels"]
    test_features = cache["test_features"]
    test_labels = cache["test_labels"]
    num_classes = args.num_classes or int(max(train_labels.max(), test_labels.max()) + 1)
    train_one_hot = one_hot(train_labels, num_classes)
    partitions = build_partitions(args, train_labels)

    started_local = time.perf_counter()
    clients = [
        local_ridge_solution(train_features[indices], train_one_hot[indices], args.gamma)
        for indices in partitions
    ]
    local_seconds = time.perf_counter() - started_local

    started_agg = time.perf_counter()
    w_aa = aa_law_aggregate(clients, args.gamma, recover=not args.no_ri)
    aa_seconds = time.perf_counter() - started_agg

    w_stats = sufficient_statistics_aggregate(clients, args.gamma)
    w_central = centralized_solution(train_features, train_one_hot)
    aa_abs, aa_rel = relative_frobenius_error(w_aa, w_central)
    stats_abs, stats_rel = relative_frobenius_error(w_stats, w_central)

    results = {
        "features": args.features,
        "num_clients": args.num_clients,
        "partition": args.partition,
        "alpha": args.alpha if args.partition == "dirichlet" else None,
        "shards_per_client": args.shards_per_client if args.partition == "sharding" else None,
        "gamma": args.gamma,
        "ri_recovery": not args.no_ri,
        "seed": args.seed,
        "train_samples": int(train_features.shape[0]),
        "test_samples": int(test_features.shape[0]),
        "feature_dim": int(train_features.shape[1]),
        "min_client_samples": int(min(len(part) for part in partitions)),
        "max_client_samples": int(max(len(part) for part in partitions)),
        "local_seconds": local_seconds,
        "aa_aggregation_seconds": aa_seconds,
        "aa_vs_central_abs": aa_abs,
        "aa_vs_central_rel": aa_rel,
        "stats_vs_central_abs": stats_abs,
        "stats_vs_central_rel": stats_rel,
        "aa_test_accuracy": accuracy(test_features, test_labels, w_aa),
        "central_test_accuracy": accuracy(test_features, test_labels, w_central),
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
