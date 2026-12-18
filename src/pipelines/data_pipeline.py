"""Data pipeline stages, driven by params.yaml.

Usage:  python -m src.pipelines.data_pipeline {index,download,preprocess,shard,all}
"""

import argparse
import json
import shutil
import time
from pathlib import Path

from src.config import load_params, resolve_path
from src.data import food101
from src.data.preprocess import preprocess
from src.data.shard import build_shards
from src.data.sharded_dataset import METADATA_NAME

PREPROCESS_INFO = "preprocess_info.json"


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def stage_index(params: dict) -> None:
    ds = params["dataset"]
    index = food101.build_index(ds["hf_repo"], ds["hf_revision"], ds["hf_split"])
    write_json(resolve_path(params["paths"]["index"]), index)
    rows = sum(len(f["row_groups"]) for f in index["files"])
    print(
        f"Indexed {len(index['files'])} files, {rows} row groups, "
        f"{len(index['class_names'])} classes @ {index['revision'][:10]}"
    )


def stage_download(params: dict) -> None:
    ds = params["dataset"]
    index = read_json(resolve_path(params["paths"]["index"]))
    classes = food101.select_classes(
        index["class_names"], ds["classes"], ds["num_classes"], params["seed"]
    )
    out_dir = fresh_dir(resolve_path(params["paths"]["raw"]))
    records = food101.download_subset(index, classes, ds["images_per_class"], out_dir)
    food101.write_manifest(records, out_dir)
    size_mb = sum((out_dir / r["path"]).stat().st_size for r in records) / 2**20
    print(f"Downloaded {len(records)} images ({size_mb:.1f} MB) for classes: {', '.join(classes)}")


def stage_preprocess(params: dict) -> None:
    pp = params["preprocess"]
    out_dir = fresh_dir(resolve_path(params["paths"]["processed"]))
    info = preprocess(
        resolve_path(params["paths"]["raw"]),
        out_dir,
        image_size=pp["image_size"],
        val_split=pp["val_split"],
        seed=params["seed"],
        jpeg_quality=pp["jpeg_quality"],
    )
    write_json(out_dir / PREPROCESS_INFO, info)
    print(
        f"Preprocessed {info['counts']} at {pp['image_size']}x{pp['image_size']}, "
        f"train mean={info['dataset_mean']} std={info['dataset_std']}"
    )


def stage_shard(params: dict) -> None:
    paths, ds = params["paths"], params["dataset"]
    processed_dir = resolve_path(paths["processed"])
    out_dir = fresh_dir(resolve_path(paths["shards"]))
    index = read_json(resolve_path(paths["index"]))
    source = {
        "name": ds["name"],
        "hf_repo": index["repo"],
        "hf_revision": index["revision"],
        "hf_split": index["split"],
        "images_per_class": ds["images_per_class"],
    }
    metadata = build_shards(
        processed_dir,
        out_dir,
        shard_size=params["shard"]["shard_size"],
        seed=params["seed"],
        preprocess_info=read_json(processed_dir / PREPROCESS_INFO),
        normalization=params["preprocess"]["normalization"],
        source=source,
    )
    write_json(out_dir / METADATA_NAME, metadata)

    splits = metadata["splits"]
    total_bytes = sum(s["bytes"] for info in splits.values() for s in info["shards"])
    stats = {
        "num_classes": metadata["num_classes"],
        "num_images": sum(info["num_samples"] for info in splits.values()),
        "train_images": splits["train"]["num_samples"],
        "val_images": splits["val"]["num_samples"],
        "train_shards": splits["train"]["num_shards"],
        "val_shards": splits["val"]["num_shards"],
        "shard_size": metadata["shard_size"],
        "shards_total_mb": round(total_bytes / 2**20, 2),
        "image_size": metadata["image_size"],
    }
    write_json(resolve_path(paths["stats"]), stats)
    print(json.dumps(stats, indent=2))


STAGES = {
    "index": stage_index,
    "download": stage_download,
    "preprocess": stage_preprocess,
    "shard": stage_shard,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(resolve_path(args.params))
    for name in STAGES if args.stage == "all" else [args.stage]:
        start = time.perf_counter()
        print(f"== {name}")
        STAGES[name](params)
        print(f"   done in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
