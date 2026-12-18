"""Datasets over the tar shards produced by the data pipeline.

- ShardIndexDataset: map-style, random access by byte offset; pairs with DistributedSampler.
- ShardedImageDataset: iterable, streams whole shards; splits shards across ranks/workers.

Images are decoded and normalized on the fly, so memory use stays flat.
"""

import io
import json
import random
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info

METADATA_NAME = "metadata.json"



def load_metadata(shards_dir: str | Path) -> dict:
    with open(Path(shards_dir) / METADATA_NAME, encoding="utf-8") as f:
        return json.load(f)


def shards_for_rank(shards: list, rank: int, world_size: int) -> list:
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} is outside world_size {world_size}")
    if len(shards) < world_size:
        raise ValueError(f"{len(shards)} shards cannot be split across {world_size} ranks")
    return shards[rank::world_size]


def iter_tar_samples(path: Path) -> Iterator[tuple[bytes, int]]:
    pending: dict[str, dict[str, bytes]] = {}
    with tarfile.open(path, "r") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            entry = pending.setdefault(key, {})
            entry[ext] = tar.extractfile(member).read()
            if "jpg" in entry and "cls" in entry:
                del pending[key]
                yield entry["jpg"], int(entry["cls"])


def index_tar(path: Path) -> list[tuple[int, int, int]]:
    """Return (jpeg_offset, jpeg_size, label) for every sample in a tar shard."""
    pending: dict[str, dict] = {}
    samples = []
    with tarfile.open(path, "r") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, _, ext = member.name.rpartition(".")
            entry = pending.setdefault(key, {})
            if ext == "jpg":
                entry["jpg"] = (member.offset_data, member.size)
            elif ext == "cls":
                entry["cls"] = int(tar.extractfile(member).read())
            if "jpg" in entry and "cls" in entry:
                del pending[key]
                samples.append((*entry["jpg"], entry["cls"]))
    return samples


class ShardIndexDataset(Dataset):
    """Map-style dataset over tar shards, for use with DistributedSampler.

    Only byte offsets are kept in memory; each item is read from its shard on demand.
    """

    def __init__(self, shards_dir: str | Path, split: str) -> None:
        self.shards_dir = Path(shards_dir)
        self.metadata = load_metadata(self.shards_dir)
        self.num_classes = self.metadata["num_classes"]
        self.shard_paths = [self.shards_dir / s["path"] for s in self.metadata["splits"][split]["shards"]]
        self.samples = [
            (shard_id, offset, size, label)
            for shard_id, path in enumerate(self.shard_paths)
            for offset, size, label in index_tar(path)
        ]
        norm = self.metadata["normalization"]
        self.mean = torch.tensor(norm["mean"]).view(3, 1, 1)
        self.std = torch.tensor(norm["std"]).view(3, 1, 1)
        self._handles: dict[int, io.BufferedReader] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        shard_id, offset, size, label = self.samples[index]
        handle = self._handles.get(shard_id)
        if handle is None:
            handle = self._handles[shard_id] = open(self.shard_paths[shard_id], "rb")  # noqa: SIM115
        handle.seek(offset)
        return decode_image(handle.read(size), self.mean, self.std), label

    def labels(self) -> list[int]:
        return [label for *_, label in self.samples]

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __del__(self) -> None:
        self.close()


def decode_image(data: bytes, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    with Image.open(io.BytesIO(data)) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)
    return (tensor - mean) / std


class ShardedImageDataset(IterableDataset):
    def __init__(
        self,
        shards_dir: str | Path,
        split: str,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        shuffle_buffer: int = 256,
        seed: int = 42,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.metadata = load_metadata(self.shards_dir)
        split_info = self.metadata["splits"][split]
        self.shards = shards_for_rank(split_info["shards"], rank, world_size)
        self.num_samples = sum(s["num_samples"] for s in self.shards)
        self.num_classes = self.metadata["num_classes"]
        self.shuffle = shuffle
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.epoch = 0
        self.transform = transform
        norm = self.metadata["normalization"]
        self.mean = torch.tensor(norm["mean"]).view(3, 1, 1)
        self.std = torch.tensor(norm["std"]).view(3, 1, 1)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def decode(self, data: bytes) -> torch.Tensor:
        return decode_image(data, self.mean, self.std)

    def _worker_shards(self) -> list:
        worker = get_worker_info()
        if worker is None:
            return list(self.shards)
        return self.shards[worker.id::worker.num_workers]

    def _samples(self, rng: random.Random) -> Iterator[tuple[bytes, int]]:
        shards = self._worker_shards()
        if self.shuffle:
            rng.shuffle(shards)
        for shard in shards:
            yield from iter_tar_samples(self.shards_dir / shard["path"])

    def __iter__(self) -> Iterator[tuple[torch.Tensor, int]]:
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        rng = random.Random(self.seed + 1000 * self.epoch + worker_id)
        samples = self._samples(rng)

        if self.shuffle and self.shuffle_buffer > 1:
            samples = self._buffered_shuffle(samples, rng)

        for data, label in samples:
            image = self.decode(data)
            if self.transform is not None:
                image = self.transform(image)
            yield image, label

    def _buffered_shuffle(self, samples: Iterator, rng: random.Random) -> Iterator:
        buffer = []
        for sample in samples:
            buffer.append(sample)
            if len(buffer) >= self.shuffle_buffer:
                yield buffer.pop(rng.randrange(len(buffer)))
        rng.shuffle(buffer)
        yield from buffer

    def __len__(self) -> int:
        return self.num_samples
