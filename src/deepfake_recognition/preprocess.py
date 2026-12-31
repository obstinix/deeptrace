"""The one path from a photo to model input.

Data preparation, training, evaluation, the API and the ONNX export all use this
module. The browser has its own port, so every step here is plain arithmetic
that TypeScript can repeat, and every number comes from preprocess.json.

    load_image -> face detection (utils/face_pipeline.py) -> align_matrix -> warp -> to_input

Pixel i covers [i, i + 1), so its centre is at i + 0.5. Eye positions use the same
continuous coordinates.
"""
from __future__ import annotations

import io
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image, ImageOps

PARAMS: dict[str, Any] = json.loads(
    Path(__file__).with_name("preprocess.json").read_text(encoding="utf-8")
)
CROP_SIZE: int = PARAMS["crop"]["size"]

_MEAN = np.array(PARAMS["input"]["mean"], dtype=np.float32)
_STD = np.array(PARAMS["input"]["std"], dtype=np.float32)

ImageSource = Union[bytes, str, Path, Image.Image]


def load_image(source: ImageSource) -> Image.Image:
    """Decode to upright RGB. Transparent areas become white."""
    if isinstance(source, bytes):
        image = Image.open(io.BytesIO(source))
    elif isinstance(source, Image.Image):
        image = source
    else:
        image = Image.open(source)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        level = PARAMS["image"]["alpha_background"]
        background = Image.new("RGBA", image.size, (level, level, level, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def align_matrix(
    eye_left: tuple[float, float], eye_right: tuple[float, float], size: int = CROP_SIZE
) -> np.ndarray:
    """2x3 matrix (rotation, scale, shift) that puts the eyes at their fixed places.

    eye_left is the eye on the left of an upright photo, which is the person's right eye.
    """
    crop = PARAMS["crop"]
    source_left, source_right = complex(*eye_left), complex(*eye_right)
    if source_left == source_right:
        raise ValueError("both eyes are at the same point")
    target_left = complex(crop["eye_left_x"] * size, crop["eye_y"] * size)
    target_right = complex(crop["eye_right_x"] * size, crop["eye_y"] * size)
    z = (target_right - target_left) / (source_right - source_left)
    shift = target_left - z * source_left
    return np.array([[z.real, -z.imag, shift.real], [z.imag, z.real, shift.imag]])


def _reflect(index: np.ndarray, n: int) -> np.ndarray:
    """Mirror out-of-range indices without repeating the edge pixel."""
    if n == 1:
        return np.zeros_like(index)
    period = 2 * (n - 1)
    index = np.mod(index, period)
    return np.where(index >= n, period - index, index)


def _source_points(matrix: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, float]:
    a, b = matrix[0, 0], matrix[1, 0]
    det = a * a + b * b
    centres = np.arange(size) + 0.5
    u = centres[None, :] - matrix[0, 2]
    v = centres[:, None] - matrix[1, 2]
    return (a * u + b * v) / det, (-b * u + a * v) / det, math.sqrt(det)


def outside_fraction(matrix: np.ndarray, width: int, height: int, size: int = CROP_SIZE) -> float:
    """Share of the crop that lies outside the photo and is filled by mirroring."""
    x, y, _ = _source_points(matrix, size)
    return float(np.mean((x < 0) | (x >= width) | (y < 0) | (y >= height)))


def warp(image: np.ndarray, matrix: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Sample a size x size uint8 crop from an H x W x 3 uint8 image."""
    height, width = image.shape[:2]
    x, y, scale = _source_points(matrix, size)

    # Average k x k blocks first when shrinking a lot, or bilinear sampling would alias.
    k = max(1, min(int(math.floor(1.0 / scale)), width, height))
    width, height = width // k, height // k
    x, y = x / k - 0.5, y / k - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    left, right = (_reflect(x0.astype(np.int64) + d, width) for d in (0, 1))
    top, bottom = (_reflect(y0.astype(np.int64) + d, height) for d in (0, 1))

    # Only the part of the photo that is needed.
    col = min(left.min(), right.min()), max(left.max(), right.max()) + 1
    row = min(top.min(), bottom.min()), max(top.max(), bottom.max()) + 1
    region = image[row[0] * k : row[1] * k, col[0] * k : col[1] * k].astype(np.float64)
    if k > 1:
        region = region.reshape(row[1] - row[0], k, col[1] - col[0], k, 3).mean(axis=(1, 3))
    left, right, top, bottom = left - col[0], right - col[0], top - row[0], bottom - row[0]

    upper = region[top, left] * (1 - fx) + region[top, right] * fx
    lower = region[bottom, left] * (1 - fx) + region[bottom, right] * fx
    return np.floor(upper * (1 - fy) + lower * fy + 0.5).astype(np.uint8)


@lru_cache(maxsize=32)
def _resize_taps(source: int, target: int) -> tuple[np.ndarray, np.ndarray]:
    """For every output pixel, the few source pixels it reads and their weights: two (target, n) arrays."""
    scale = source / target
    support = max(scale, 1.0)
    centres = (np.arange(target) + 0.5) * scale
    distance = np.abs(np.arange(source)[None, :] + 0.5 - centres[:, None])
    weights = np.maximum(0.0, 1.0 - distance / support)
    weights /= weights.sum(axis=1, keepdims=True)
    count = int((weights > 0).sum(axis=1).max())
    first = np.minimum((weights > 0).argmax(axis=1), source - count)
    index = first[:, None] + np.arange(count)
    return index, np.take_along_axis(weights, index, axis=1).astype(np.float32)


def to_input(crop: np.ndarray | Image.Image, size: int) -> np.ndarray:
    """Turn a face crop into a normalised float32 array shaped (3, size, size)."""
    pixels = np.asarray(crop.convert("RGB") if isinstance(crop, Image.Image) else crop)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
        raise ValueError(f"expected an H x W x 3 uint8 crop, got {pixels.shape} {pixels.dtype}")
    values = pixels.astype(np.float32)
    index, weights = _resize_taps(pixels.shape[0], size)
    values = sum(values[index[:, k]] * weights[:, k, None, None] for k in range(index.shape[1]))
    index, weights = _resize_taps(pixels.shape[1], size)
    values = sum(values[:, index[:, k]] * weights[:, k, None] for k in range(index.shape[1]))
    return np.ascontiguousarray(((values / 255 - _MEAN) / _STD).transpose(2, 0, 1), dtype=np.float32)


def to_input_batch(crops, size: int):
    """to_input for a uint8 tensor shaped (N, H, W, 3), on whatever device it is on. Used in training."""
    import torch

    def matrix(source: int):
        index, weights = _resize_taps(source, size)
        full = np.zeros((size, source), dtype=np.float32)
        np.add.at(full, (np.arange(size)[:, None], index), weights)
        return torch.from_numpy(full).to(crops.device)

    values = crops.permute(0, 3, 1, 2).float()
    values = matrix(crops.shape[1]) @ values @ matrix(crops.shape[2]).T
    mean, std = (torch.from_numpy(v).to(crops.device)[:, None, None] for v in (_MEAN, _STD))
    return (values / 255 - mean) / std


def to_tensor(crop: np.ndarray | Image.Image, size: int):
    """to_input as a torch tensor."""
    import torch

    return torch.from_numpy(to_input(crop, size))


def save_crop(crop: Image.Image, path: Path) -> None:
    """Store a crop the same way for every class and dataset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(path, format="JPEG", quality=PARAMS["crop"]["jpeg_quality"], subsampling=0)
