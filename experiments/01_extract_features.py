"""Extract frozen ResNet-18 features for CIFAR datasets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.datasets import load_cifar, make_loader  # noqa: E402
from models.backbones import build_resnet18_feature_extractor, get_device  # noqa: E402
from utils.features import extract_features, save_feature_cache  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--data-root", default="cache/data")
    parser.add_argument("--output", default="cache/features/cifar10_resnet18.npz")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
    started = time.perf_counter()
    device = get_device(args.device)
    model, transform = build_resnet18_feature_extractor(pretrained=not args.no_pretrained)

    dataset_name = "cifar-100" if args.dataset == "cifar100" else "cifar-10"
    train_dataset = load_cifar(
        dataset_name,
        args.data_root,
        train=True,
        transform=transform,
        download=not args.no_download,
        max_samples=args.max_train,
    )
    test_dataset = load_cifar(
        dataset_name,
        args.data_root,
        train=False,
        transform=transform,
        download=not args.no_download,
        max_samples=args.max_test,
    )
    train_loader = make_loader(train_dataset, args.batch_size, args.num_workers)
    test_loader = make_loader(test_dataset, args.batch_size, args.num_workers)

    train_features, train_labels = extract_features(model, train_loader, device)
    test_features, test_labels = extract_features(model, test_loader, device)

    metadata = {
        "dataset": "CIFAR-100" if args.dataset == "cifar100" else "CIFAR-10",
        "backbone": "resnet18",
        "pretrained": not args.no_pretrained,
        "device": str(device),
        "train_samples": int(train_features.shape[0]),
        "test_samples": int(test_features.shape[0]),
        "feature_dim": int(train_features.shape[1]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_feature_cache(
        args.output,
        train_features,
        train_labels,
        test_features,
        test_labels,
        metadata,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
