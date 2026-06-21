"""Evaluate a centralized analytic classifier on cached features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afl import centralized_solution, one_hot  # noqa: E402
from utils.features import load_feature_cache  # noqa: E402


def accuracy(features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    logits = features @ weights
    predictions = np.argmax(logits, axis=1)
    return float(np.mean(predictions == labels))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="cache/features/cifar10_resnet18.npz")
    parser.add_argument("--num-classes", type=int, default=None)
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
    weights = centralized_solution(train_features, train_one_hot)

    results = {
        "train_samples": int(train_features.shape[0]),
        "test_samples": int(test_features.shape[0]),
        "feature_dim": int(train_features.shape[1]),
        "train_accuracy": accuracy(train_features, train_labels, weights),
        "test_accuracy": accuracy(test_features, test_labels, weights),
    }
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
