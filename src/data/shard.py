"""Pack processed images into WebDataset-style tar shards and write dataset metadata.

Each sample is stored as two tar members sharing a key: `<key>.jpg` and `<key>.cls`.
Tar headers use fixed metadata so the same inputs always produce identical shards.
"""

import hashlib
import io
import random
import tarfile
from collections import Counter
from pathlib import Path

from src.data.preprocess import IMAGENET_MEAN, IMAGENET_STD, read_splits



def _add_member(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def sha256_file(path: Path, chunk_size: int = 2**20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_split_shards(
    items: list[dict],
    processed_dir: Path,
    out_dir: Path,
    split: str,
    class_to_idx: dict[str, int],
    shard_size: int,
    seed: int,
) -> list[dict]:
    items = sorted(items, key=lambda r: r["path"])
    random.Random(seed).shuffle(items)
    split_dir = out_dir / split
    split_dir.mkdir(parents=True, exist_ok=True)

    shards = []
    for shard_id, start in enumerate(range(0, len(items), shard_size)):
        chunk = items[start:start + shard_size]
        name = f"{split}-{shard_id:05d}.tar"
        path = split_dir / name
        with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as tar:
            for offset, item in enumerate(chunk):
                key = f"{split}_{start + offset:06d}"
                _add_member(tar, f"{key}.jpg", (processed_dir / item["path"]).read_bytes())
                _add_member(tar, f"{key}.cls", str(class_to_idx[item["label"]]).encode())
        shards.append({
            "path": f"{split}/{name}",
            "num_samples": len(chunk),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return shards


def build_shards(
    processed_dir: Path,
    out_dir: Path,
    shard_size: int,
    seed: int,
    preprocess_info: dict,
    normalization: str,
    source: dict,
) -> dict:
    if shard_size < 1:
        raise ValueError("shard_size must be positive")
    if normalization not in ("dataset", "imagenet"):
        raise ValueError("normalization must be 'dataset' or 'imagenet'")

    splits = read_splits(processed_dir)
    classes = sorted({row["label"] for rows in splits.values() for row in rows})
    class_to_idx = {name: i for i, name in enumerate(classes)}

    split_info = {}
    for split in sorted(splits):
        items = splits[split]
        shards = write_split_shards(items, processed_dir, out_dir, split, class_to_idx, shard_size, seed)
        per_class = Counter(row["label"] for row in items)
        split_info[split] = {
            "num_samples": len(items),
            "num_shards": len(shards),
            "per_class": {name: per_class[name] for name in classes},
            "shards": shards,
        }

    if normalization == "dataset":
        mean, std = preprocess_info["dataset_mean"], preprocess_info["dataset_std"]
    else:
        mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)

    return {
        "dataset": source.get("name", "food101"),
        "source": source,
        "seed": seed,
        "image_size": preprocess_info["image_size"],
        "val_split": preprocess_info["val_split"],
        "num_classes": len(classes),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "format": "webdataset-tar (<key>.jpg, <key>.cls)",
        "shard_size": shard_size,
        "normalization": {
            "source": normalization,
            "mean": mean,
            "std": std,
            "dataset_mean": preprocess_info["dataset_mean"],
            "dataset_std": preprocess_info["dataset_std"],
        },
        "splits": split_info,
    }
