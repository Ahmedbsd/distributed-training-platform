"""Resize raw images, split them into train/validation and compute normalization stats."""

import csv
import io
import random
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from src.data.food101 import MANIFEST_NAME, read_manifest

SPLITS_NAME = "splits.csv"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resize_center_crop(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    scale = size / min(image.size)
    width, height = (max(size, round(d * scale)) for d in image.size)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    left, top = (width - size) // 2, (height - size) // 2
    return image.crop((left, top, left + size, top + size))


def stratified_split(records: list[dict], val_split: float, seed: int) -> dict[str, list[dict]]:
    if not 0 < val_split < 1:
        raise ValueError("val_split must be between 0 and 1")
    by_class = defaultdict(list)
    for record in sorted(records, key=lambda r: r["path"]):
        by_class[record["label"]].append(record)

    rng = random.Random(seed)
    splits = {"train": [], "val": []}
    for label in sorted(by_class):
        items = by_class[label]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_split))
        splits["val"].extend(items[:n_val])
        splits["train"].extend(items[n_val:])
    return splits


class RunningStats:
    """Per-channel mean and std over pixels, accumulated one image at a time."""

    def __init__(self) -> None:
        self.total = np.zeros(3)
        self.total_sq = np.zeros(3)
        self.count = 0

    def update(self, image: Image.Image) -> None:
        pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3) / 255.0
        self.total += pixels.sum(axis=0)
        self.total_sq += np.square(pixels).sum(axis=0)
        self.count += pixels.shape[0]

    def result(self) -> tuple[list[float], list[float]]:
        mean = self.total / self.count
        std = np.sqrt(np.maximum(self.total_sq / self.count - np.square(mean), 0.0))
        return [round(float(v), 6) for v in mean], [round(float(v), 6) for v in std]


def preprocess(
    raw_dir: Path,
    out_dir: Path,
    image_size: int,
    val_split: float,
    seed: int,
    jpeg_quality: int = 95,
) -> dict:
    records = read_manifest(raw_dir / MANIFEST_NAME)
    if not records:
        raise ValueError(f"No images listed in {raw_dir / MANIFEST_NAME}")

    splits = stratified_split(records, val_split, seed)
    stats = RunningStats()
    rows = []
    for split, items in splits.items():
        for record in items:
            with Image.open(raw_dir / record["path"]) as image:
                processed = resize_center_crop(image, image_size)
            if split == "train":
                stats.update(processed)
            relative = PurePosixPath(split, record["path"])
            target = out_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            processed.save(buffer, format="JPEG", quality=jpeg_quality)
            target.write_bytes(buffer.getvalue())
            rows.append({"split": split, "path": relative.as_posix(), "label": record["label"]})

    with open(out_dir / SPLITS_NAME, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "path", "label"])
        writer.writeheader()
        writer.writerows(rows)

    mean, std = stats.result()
    return {
        "image_size": image_size,
        "val_split": val_split,
        "seed": seed,
        "counts": {split: len(items) for split, items in splits.items()},
        "dataset_mean": mean,
        "dataset_std": std,
    }


def read_splits(processed_dir: Path) -> dict[str, list[dict]]:
    splits = defaultdict(list)
    with open(processed_dir / SPLITS_NAME, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            splits[row["split"]].append(row)
    return dict(splits)
