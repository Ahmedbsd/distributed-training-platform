"""Index and download a class-balanced subset of Food-101 from the Hugging Face Hub.

The Parquet files on the Hub store images grouped by class, in row groups of about
100 images. Indexing reads only the small label column of each row group, so a
subset download fetches just the row groups that hold the requested classes.
"""

import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

MANIFEST_NAME = "manifest.csv"
MANIFEST_FIELDS = ["path", "label", "source_file", "row_group", "row"]


def _hub_path(repo: str, revision: str, filename: str) -> str:
    return f"datasets/{repo}@{revision}/{filename}"


def resolve_revision(repo: str, revision: str) -> str:
    return HfApi().dataset_info(repo, revision=revision).sha


def list_parquet_files(repo: str, revision: str, split: str) -> list[str]:
    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.endswith(".parquet") and PurePosixPath(f).name.startswith(f"{split}-"))


def _index_file(fs: HfFileSystem, repo: str, revision: str, filename: str) -> dict:
    with fs.open(_hub_path(repo, revision, filename), "rb", block_size=2**16) as fh:
        parquet = pq.ParquetFile(fh)
        class_names = json.loads(parquet.schema_arrow.metadata[b"huggingface"])["info"][
            "features"]["label"]["names"]
        row_groups = []
        for i in range(parquet.metadata.num_row_groups):
            labels = parquet.read_row_group(i, columns=["label"]).column("label").to_pylist()
            row_groups.append({str(k): v for k, v in sorted(Counter(labels).items())})
    return {"file": filename, "class_names": class_names, "row_groups": row_groups}


def build_index(repo: str, revision: str, split: str, workers: int = 4) -> dict:
    sha = resolve_revision(repo, revision)
    files = list_parquet_files(repo, sha, split)
    if not files:
        raise FileNotFoundError(f"No '{split}' Parquet files found in {repo}@{sha}")

    fs = HfFileSystem()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        indexed = list(pool.map(lambda f: _index_file(fs, repo, sha, f), files))

    counts = Counter()
    for entry in indexed:
        for group in entry["row_groups"]:
            counts.update({int(k): v for k, v in group.items()})

    return {
        "repo": repo,
        "revision": sha,
        "split": split,
        "class_names": indexed[0]["class_names"],
        "images_per_class": {str(k): counts[k] for k in sorted(counts)},
        "files": [{"file": e["file"], "row_groups": e["row_groups"]} for e in indexed],
    }


def select_classes(class_names: list[str], requested: list[str], num_classes: int, seed: int) -> list[str]:
    if requested:
        unknown = sorted(set(requested) - set(class_names))
        if unknown:
            raise ValueError(f"Unknown Food-101 classes: {unknown}")
        return sorted(requested)
    if not 0 < num_classes <= len(class_names):
        raise ValueError(f"num_classes must be between 1 and {len(class_names)}")
    return sorted(random.Random(seed).sample(class_names, num_classes))


def plan_row_groups(index: dict, label_ids: set[int], per_class: int) -> list[tuple[str, int]]:
    needed = dict.fromkeys(label_ids, per_class)
    plan = []
    for entry in index["files"]:
        for i, group in enumerate(entry["row_groups"]):
            useful = False
            for label, count in group.items():
                label = int(label)
                if needed.get(label, 0) > 0:
                    needed[label] -= min(count, needed[label])
                    useful = True
            if useful:
                plan.append((entry["file"], i))
    short = {label: n for label, n in needed.items() if n > 0}
    if short:
        raise ValueError(f"Not enough images for labels {short} (requested {per_class} per class)")
    return plan


def download_subset(index: dict, classes: list[str], per_class: int, out_dir: Path) -> list[dict]:
    names = index["class_names"]
    label_ids = {names.index(c) for c in classes}
    plan = plan_row_groups(index, label_ids, per_class)

    by_file: dict[str, list[int]] = defaultdict(list)
    for filename, group in plan:
        by_file[filename].append(group)

    remaining = dict.fromkeys(label_ids, per_class)
    records = []
    fs = HfFileSystem()
    for filename, groups in by_file.items():
        with fs.open(_hub_path(index["repo"], index["revision"], filename), "rb") as fh:
            parquet = pq.ParquetFile(fh)
            for group in groups:
                table = parquet.read_row_group(group, columns=["image", "label"])
                images = table.column("image").to_pylist()
                labels = table.column("label").to_pylist()
                for row, (image, label) in enumerate(zip(images, labels, strict=True)):
                    if remaining.get(label, 0) <= 0:
                        continue
                    remaining[label] -= 1
                    class_name = names[label]
                    stem = PurePosixPath(image.get("path") or "").stem or f"{group}_{row}"
                    relative = PurePosixPath(class_name, f"{stem}.jpg")
                    target = out_dir / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(image["bytes"])
                    records.append({
                        "path": relative.as_posix(),
                        "label": class_name,
                        "source_file": filename,
                        "row_group": group,
                        "row": row,
                    })
    records.sort(key=lambda r: r["path"])
    return records


def write_manifest(records: list[dict], out_dir: Path) -> Path:
    path = out_dir / MANIFEST_NAME
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return path


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
