"""Turn an uploaded image into the tensor the trained ResNet-50 expects.

The steps mirror training exactly:
- the data pipeline resizes the shorter side and center-crops to `crop_size` (224);
- the trainer normalizes with the dataset statistics and resizes the batch to `input_size` (112).
"""

import io
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError


class InvalidImage(ValueError):
    """The uploaded bytes are not an image PIL can read."""


@dataclass(frozen=True)
class Preprocessing:
    crop_size: int
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @classmethod
    def from_dict(cls, data: dict) -> "Preprocessing":
        return cls(
            crop_size=int(data["crop_size"]),
            input_size=int(data["input_size"]),
            mean=tuple(data["mean"]),
            std=tuple(data["std"]),
        )


def open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImage("not a readable image file") from exc
    return image.convert("RGB")


def resize_center_crop(image: Image.Image, size: int) -> Image.Image:
    """Shorter side to `size`, then a center crop (as src.data.preprocess.resize_center_crop)."""
    scale = size / min(image.size)
    width, height = (max(size, round(d * scale)) for d in image.size)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    left, top = (width - size) // 2, (height - size) // 2
    return image.crop((left, top, left + size, top + size))


def to_tensor(image: Image.Image, cfg: Preprocessing) -> torch.Tensor:
    """One normalized CHW float tensor at the crop size."""
    array = np.asarray(resize_center_crop(image, cfg.crop_size), dtype=np.uint8)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(cfg.mean).view(3, 1, 1)
    std = torch.tensor(cfg.std).view(3, 1, 1)
    return (tensor - mean) / std


def to_batch(images: list[bytes], cfg: Preprocessing) -> torch.Tensor:
    """NCHW batch at the model's input size."""
    batch = torch.stack([to_tensor(open_image(data), cfg) for data in images])
    if batch.shape[-1] != cfg.input_size:
        batch = F.interpolate(
            batch, size=cfg.input_size, mode="bilinear", antialias=True, align_corners=False
        )
    return batch
