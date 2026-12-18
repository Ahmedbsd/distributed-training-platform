from collections import Counter

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.food101 import plan_row_groups, select_classes, write_manifest
from src.data.preprocess import preprocess, read_splits, resize_center_crop, stratified_split
from src.data.shard import build_shards
from src.data.sharded_dataset import ShardedImageDataset, shards_for_rank
from src.pipelines.data_pipeline import write_json

CLASSES = ["churros", "pizza", "ramen"]
PER_CLASS = 10
SIZE = 32


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)
    records = []
    for label in CLASSES:
        (root / label).mkdir()
        for i in range(PER_CLASS):
            width, height = int(rng.integers(40, 90)), int(rng.integers(40, 90))
            pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(root / label / f"{i}.jpg")
            records.append(
                {
                    "path": f"{label}/{i}.jpg",
                    "label": label,
                    "source_file": "x",
                    "row_group": 0,
                    "row": i,
                }
            )
    write_manifest(records, root)
    return root


@pytest.fixture(scope="module")
def shards_dir(raw_dir, tmp_path_factory):
    processed = tmp_path_factory.mktemp("processed")
    out = tmp_path_factory.mktemp("shards")
    info = preprocess(raw_dir, processed, image_size=SIZE, val_split=0.2, seed=7)
    metadata = build_shards(
        processed,
        out,
        shard_size=6,
        seed=7,
        preprocess_info=info,
        normalization="dataset",
        source={"name": "food101"},
    )
    write_json(out / "metadata.json", metadata)
    return out


def test_select_classes_is_seeded_and_validates():
    names = [f"c{i}" for i in range(101)]
    assert select_classes(names, [], 5, seed=1) == select_classes(names, [], 5, seed=1)
    assert select_classes(names, ["c3", "c1"], 5, seed=1) == ["c1", "c3"]
    with pytest.raises(ValueError):
        select_classes(names, ["sushi"], 5, seed=1)


def test_plan_row_groups_fetches_only_needed_groups():
    index = {
        "files": [
            {"file": "a", "row_groups": [{"0": 100}, {"0": 50, "1": 50}, {"2": 100}]},
            {"file": "b", "row_groups": [{"1": 100}, {"3": 100}]},
        ]
    }
    assert plan_row_groups(index, {0, 1}, 120) == [("a", 0), ("a", 1), ("b", 0)]
    with pytest.raises(ValueError):
        plan_row_groups(index, {3}, 500)


def test_resize_center_crop_outputs_square():
    image = Image.new("RGB", (300, 120))
    assert resize_center_crop(image, 224).size == (224, 224)


def test_stratified_split_is_balanced_and_reproducible():
    records = [{"path": f"{c}/{i}", "label": c} for c in CLASSES for i in range(10)]
    first = stratified_split(records, 0.2, seed=3)
    second = stratified_split(list(reversed(records)), 0.2, seed=3)
    assert first == second
    assert Counter(r["label"] for r in first["val"]) == dict.fromkeys(CLASSES, 2)


def test_preprocess_and_shards(shards_dir):
    from src.data.sharded_dataset import load_metadata

    metadata = load_metadata(shards_dir)
    train, val = metadata["splits"]["train"], metadata["splits"]["val"]
    assert metadata["classes"] == CLASSES
    assert train["num_samples"] == 24 and val["num_samples"] == 6
    assert train["num_shards"] == 4 and val["num_shards"] == 1
    assert all(len(s["sha256"]) == 64 for s in train["shards"])
    assert len(metadata["normalization"]["mean"]) == 3


def test_processed_images_are_resized(raw_dir, shards_dir, tmp_path):
    preprocess(raw_dir, tmp_path, image_size=SIZE, val_split=0.2, seed=7)
    for rows in read_splits(tmp_path).values():
        for row in rows:
            with Image.open(tmp_path / row["path"]) as image:
                assert image.size == (SIZE, SIZE)


def test_shards_are_deterministic(raw_dir, tmp_path):
    hashes = []
    for run in ("a", "b"):
        processed, out = tmp_path / run / "p", tmp_path / run / "s"
        info = preprocess(raw_dir, processed, image_size=SIZE, val_split=0.2, seed=7)
        metadata = build_shards(processed, out, 6, 7, info, "dataset", {"name": "food101"})
        hashes.append([s["sha256"] for s in metadata["splits"]["train"]["shards"]])
    assert hashes[0] == hashes[1]


def test_dataset_streams_normalized_tensors(shards_dir):
    dataset = ShardedImageDataset(shards_dir, "train", shuffle=True, seed=1)
    loader = DataLoader(dataset, batch_size=8)
    images, labels = next(iter(loader))
    assert images.shape == (8, 3, SIZE, SIZE)
    assert images.dtype == torch.float32
    assert labels.max() < len(CLASSES)
    assert sum(len(batch[1]) for batch in loader) == len(dataset) == 24


def test_ranks_get_disjoint_complete_shards(shards_dir):
    seen = []
    for rank in range(2):
        dataset = ShardedImageDataset(shards_dir, "train", rank=rank, world_size=2, shuffle=False)
        seen.append({(img.sum().item(), label) for img, label in dataset})
    assert not seen[0] & seen[1]
    assert len(seen[0]) + len(seen[1]) == 24
    with pytest.raises(ValueError):
        shards_for_rank([1], rank=0, world_size=2)


def test_shuffle_changes_with_epoch(shards_dir):
    dataset = ShardedImageDataset(shards_dir, "train", shuffle=True, seed=1)

    def order():
        return [img.sum().item() for img, _ in dataset]

    first = order()
    assert order() == first
    dataset.set_epoch(1)
    second = order()
    assert second != first and sorted(second) == sorted(first)
