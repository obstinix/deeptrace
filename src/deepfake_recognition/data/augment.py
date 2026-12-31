"""Training augmentation: what happens to pictures on their way through the internet.

Works on uint8 crops and never looks at the label, so both classes are treated alike.
All randomness comes from the generator passed in, which makes every sample repeatable.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

# Each entry has a probability "p" and its ranges. A config may override single values.
DEFAULTS: dict[str, dict[str, Any]] = {
    "flip": {"p": 0.5},
    "affine": {"p": 0.5, "degrees": 6.0, "scale": [0.94, 1.08], "shift": 0.03},
    "colour": {"p": 0.8, "brightness": 0.25, "contrast": 0.25, "saturation": 0.25, "hue": 6.0},
    "grey": {"p": 0.05},
    "rescale": {"p": 0.5, "factor": [0.3, 0.9]},
    "blur": {"p": 0.25, "sigma": [0.3, 1.8]},
    "noise": {"p": 0.25, "sigma": [1.0, 9.0]},
    "jpeg": {"p": 0.7, "quality": [30, 95]},
    "erase": {"p": 0.25, "area": [0.02, 0.12]},
}
_INTERPOLATIONS = (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA)


def merged(overrides: dict[str, dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """DEFAULTS with some values replaced. Unknown names are an error, not ignored."""
    result = {name: dict(values) for name, values in DEFAULTS.items()}
    for name, values in (overrides or {}).items():
        unknown = [f"{name}.{key}" for key in values if key not in result.get(name, {})]
        if name not in result or unknown:
            raise ValueError(f"unknown augmentation setting: {', '.join(unknown) or name}")
        result[name].update(values)
    return result


@lru_cache(maxsize=1)
def _noise_bank() -> np.ndarray:
    """Fixed Gaussian noise. Each use takes a random window, which is far cheaper than drawing new noise."""
    return np.random.default_rng(0).standard_normal((768, 768, 3), dtype=np.float32)


def _affine(image, rng, degrees, scale, shift):
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-degrees, degrees), rng.uniform(*scale))
    matrix[:, 2] += rng.uniform(-shift, shift, 2) * (w, h)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _colour(image, rng, brightness, contrast, saturation, hue):
    # Every step maps a value to a value, so it can be done with 256-entry tables.
    levels = np.arange(256, dtype=np.float32)
    mean = float(np.mean(cv2.mean(image)[:3]))
    light, strength = rng.uniform(1 - brightness, 1 + brightness), rng.uniform(1 - contrast, 1 + contrast)
    table = np.clip((levels - mean) * light * strength + mean * light + 0.5, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(cv2.LUT(image, table), cv2.COLOR_RGB2HSV)
    tables = np.stack([
        (levels + round(rng.uniform(-hue, hue))) % 180,
        np.clip(levels * rng.uniform(1 - saturation, 1 + saturation) + 0.5, 0, 255),
        levels,
    ], axis=-1).astype(np.uint8)
    return cv2.cvtColor(cv2.LUT(hsv, tables[:, None]), cv2.COLOR_HSV2RGB)


def _rescale(image, rng, factor):
    h, w = image.shape[:2]
    f = rng.uniform(*factor)
    small = cv2.resize(image, (max(8, round(w * f)), max(8, round(h * f))),
                       interpolation=_INTERPOLATIONS[rng.integers(3)])
    return cv2.resize(small, (w, h), interpolation=_INTERPOLATIONS[rng.integers(2)])


def _noise(image, rng, sigma):
    h, w = image.shape[:2]
    bank = _noise_bank()
    y, x = rng.integers(0, bank.shape[0] - h + 1), rng.integers(0, bank.shape[1] - w + 1)
    return cv2.add(image, np.ascontiguousarray(bank[y:y + h, x:x + w]) * np.float32(rng.uniform(*sigma)), dtype=cv2.CV_8U)


def _jpeg(image, rng, quality):
    q = int(rng.integers(quality[0], quality[1] + 1))
    ok, data = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _erase(image, rng, area):
    h, w = image.shape[:2]
    size, ratio = rng.uniform(*area) * h * w, np.exp(rng.uniform(-0.7, 0.7))
    eh, ew = min(h, round((size * ratio) ** 0.5)), min(w, round((size / ratio) ** 0.5))
    y, x = rng.integers(0, h - eh + 1), rng.integers(0, w - ew + 1)
    image = image.copy()
    image[y:y + eh, x:x + ew] = rng.integers(0, 256, 3)
    return image


def augment(image: np.ndarray, rng: np.random.Generator, settings: dict[str, dict[str, Any]]) -> np.ndarray:
    """Return a changed copy of an H x W x 3 uint8 crop. JPEG comes near the end, as it does online."""
    steps = {
        "flip": lambda x, r: x[:, ::-1].copy(),
        "affine": _affine, "colour": _colour,
        "grey": lambda x, r: cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB),
        "rescale": _rescale,
        "blur": lambda x, r, sigma: cv2.GaussianBlur(x, (0, 0), r.uniform(*sigma)),
        "noise": _noise, "jpeg": _jpeg, "erase": _erase,
    }
    for name, step in steps.items():
        options = {key: value for key, value in settings[name].items() if key != "p"}
        if rng.random() < settings[name]["p"]:
            image = step(image, rng, **options)
    return image
