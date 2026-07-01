"""Create AFL image-classification manifests for CraneLab datasets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def steeldefectx(root: Path):
    train_json = json.loads((root / "train-text.json").read_text(encoding="utf-8"))
    test_json = json.loads((root / "val-text.json").read_text(encoding="utf-8"))
    classes = sorted({item["class_name"] for item in train_json + test_json})
    class_to_index = {name: index for index, name in enumerate(classes)}
    rows = []
    for split, directory, records in (("train", "train", train_json), ("test", "val", test_json)):
        for item in records:
            path = root / directory / item["image_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
            name = item["class_name"]
            rows.append((split, path.resolve(), class_to_index[name], name))
    return rows


def imagefolder(root: Path):
    split_names = [("train", "train"), ("test", "test")]
    class_names = sorted(
        {directory.name for _, split in split_names for directory in (root / split).iterdir() if directory.is_dir()}
    )
    class_to_index = {name: index for index, name in enumerate(class_names)}
    rows = []
    for output_split, directory_name in split_names:
        for name in class_names:
            directory = root / directory_name / name
            if not directory.is_dir():
                continue
            for path in sorted(directory.rglob("*")):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    rows.append((output_split, path.resolve(), class_to_index[name], name))
    return rows


def insplad(root: Path, asset: str | None):
    source = root / "defect_supervised"
    if not asset:
        available = sorted(path.name for path in source.iterdir() if path.is_dir())
        raise ValueError(f"--asset is required for InsPLAD; choose one of {available}")
    asset_root = source / asset
    if not asset_root.is_dir():
        raise FileNotFoundError(asset_root)
    records = []
    for source_split, output_split in (("train", "train"), ("val", "test")):
        split_dir = asset_root / source_split
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            state = class_dir.name.lower()
            state = {"normal": "good", "corrosão": "rust"}.get(state, state)
            for path in sorted(class_dir.rglob("*")):
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    records.append((output_split, path.resolve(), state))
    classes = sorted({record[2] for record in records})
    class_to_index = {name: index for index, name in enumerate(classes)}
    return [(split, path, class_to_index[name], name) for split, path, name in records]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["steeldefectx", "imagefolder", "insplad"],
        required=True,
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.dataset == "insplad":
        rows = insplad(args.root, args.asset)
    elif args.dataset == "steeldefectx":
        rows = steeldefectx(args.root)
    else:
        rows = imagefolder(args.root)
    if not rows:
        raise ValueError("no images found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "path", "label", "class_name"])
        writer.writerows(rows)
    counts = {split: sum(row[0] == split for row in rows) for split in ("train", "test")}
    print(json.dumps({"output": str(args.output), **counts}, indent=2))


if __name__ == "__main__":
    main()
