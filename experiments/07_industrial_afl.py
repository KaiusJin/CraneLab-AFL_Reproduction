"""Frozen-backbone AFL linear readout for image classification datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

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


class ManifestDataset(Dataset):
    def __init__(self, rows: list[tuple[Path, int]], transform) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        path, label = self.rows[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image), label


def load_manifest(path: Path, split: str) -> tuple[list[tuple[Path, int]], dict[int, str]]:
    rows: list[tuple[Path, int]] = []
    names: dict[int, str] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != split:
                continue
            image_path = Path(row["path"]).expanduser()
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            label = int(row["label"])
            rows.append((image_path, label))
            names[label] = row.get("class_name", str(label))
    if not rows:
        raise ValueError(f"manifest contains no rows for split {split!r}")
    return rows, names


def build_backbone(name: str):
    if name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = nn.Identity()
        transform = weights.transforms()
        feature_dim = 2048
    elif name == "deit_small":
        import timm
        from timm.data import create_transform, resolve_data_config

        model = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True, num_classes=0)
        transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
        feature_dim = int(model.num_features)
    else:
        raise ValueError(f"unsupported backbone {name!r}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, transform, feature_dim


@torch.inference_mode()
def extract(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model = model.to(device)
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for images, target in loader:
        output = model(images.to(device, non_blocking=True))
        if output.ndim > 2:
            output = output.flatten(1)
        features.append(output.detach().cpu().numpy().astype(np.float64, copy=False))
        labels.append(target.numpy().astype(np.int64, copy=False))
    return np.concatenate(features), np.concatenate(labels)


def l2_normalize(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def accuracy(features: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    return float(np.mean(np.argmax(features @ weights, axis=1) == labels))


def classification_metrics(
    features: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    num_classes: int,
) -> dict[str, object]:
    predictions = np.argmax(features @ weights, axis=1)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    recalls = []
    f1_scores = []
    for index in range(num_classes):
        true_positive = confusion[index, index]
        false_negative = confusion[index].sum() - true_positive
        false_positive = confusion[:, index].sum() - true_positive
        recall = true_positive / max(true_positive + false_negative, 1)
        precision = true_positive / max(true_positive + false_positive, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-15)
        recalls.append(float(recall))
        f1_scores.append(float(f1))
    return {
        "accuracy": float(np.mean(predictions == labels)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class_recall": recalls,
        "confusion_matrix": confusion.tolist(),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--backbone", choices=["deit_small", "resnet50"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--num-clients", type=int, default=5)
    parser.add_argument("--partition", choices=["iid", "dirichlet"], default="dirichlet")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def get_device(preference: str) -> torch.device:
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    os.environ.setdefault("TORCH_HOME", str(ROOT / "cache" / "torch"))
    started = time.perf_counter()
    train_rows, train_names = load_manifest(args.manifest, "train")
    test_rows, test_names = load_manifest(args.manifest, "test")
    class_names = train_names | test_names
    labels_seen = sorted(class_names)
    if labels_seen != list(range(len(labels_seen))):
        raise ValueError("labels must be contiguous integers starting at zero")

    model, transform, raw_dim = build_backbone(args.backbone)
    device = get_device(args.device)
    loader_options = dict(batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    train_features, train_labels = extract(
        model, DataLoader(ManifestDataset(train_rows, transform), **loader_options), device
    )
    test_features, test_labels = extract(
        model, DataLoader(ManifestDataset(test_rows, transform), **loader_options), device
    )
    train_features = l2_normalize(train_features)
    test_features = l2_normalize(test_features)

    num_classes = len(class_names)
    targets = one_hot(train_labels, num_classes)
    if args.partition == "iid":
        partitions = iid_partition(len(train_labels), args.num_clients, args.seed)
    else:
        partitions = dirichlet_partition(
            train_labels, args.num_clients, args.alpha, args.seed, min_size=1
        )
    clients = [
        local_ridge_solution(train_features[indices], targets[indices], args.gamma)
        for indices in partitions
    ]
    afl_weights = aa_law_aggregate(clients, args.gamma, recover=True)
    central_weights = centralized_solution(train_features, targets)
    _, relative_error = relative_frobenius_error(afl_weights, central_weights)
    train_metrics = classification_metrics(
        train_features, train_labels, afl_weights, num_classes
    )
    test_metrics = classification_metrics(
        test_features, test_labels, afl_weights, num_classes
    )
    central_test_metrics = classification_metrics(
        test_features, test_labels, central_weights, num_classes
    )

    result = {
        "dataset": args.dataset_name,
        "backbone": args.backbone,
        "pretraining": "ImageNet-1K",
        "raw_feature_dim": raw_dim,
        "feature_dim": int(train_features.shape[1]),
        "random_projection_dim": None,
        "l2_normalized": True,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256(args.manifest),
        "train_samples": len(train_labels),
        "test_samples": len(test_labels),
        "num_classes": num_classes,
        "class_names": [class_names[index] for index in range(num_classes)],
        "device": str(device),
        "num_clients": args.num_clients,
        "partition": args.partition,
        "alpha": args.alpha if args.partition == "dirichlet" else None,
        "gamma": args.gamma,
        "min_client_samples": min(len(indices) for indices in partitions),
        "max_client_samples": max(len(indices) for indices in partitions),
        "afl_train_accuracy": train_metrics["accuracy"],
        "afl_test_accuracy": test_metrics["accuracy"],
        "afl_test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "afl_test_macro_f1": test_metrics["macro_f1"],
        "afl_test_per_class_recall": test_metrics["per_class_recall"],
        "afl_test_confusion_matrix": test_metrics["confusion_matrix"],
        "central_test_accuracy": central_test_metrics["accuracy"],
        "central_test_balanced_accuracy": central_test_metrics["balanced_accuracy"],
        "central_test_macro_f1": central_test_metrics["macro_f1"],
        "afl_vs_central_relative_error": relative_error,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
