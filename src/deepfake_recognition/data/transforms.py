"""Augmentation, plus thin wrappers around the shared preprocessing.

Train transforms change the crop and return an image. The shared to_tensor step
always comes last, so training and inference resize and normalise the same way.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
import torchvision.transforms as T
from PIL import Image, ImageEnhance, ImageOps

from deepfake_recognition.preprocess import to_tensor


def get_train_transforms() -> T.Compose:
    """Crop image in, augmented crop image out."""
    return T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.RandomAffine(degrees=5, translate=(0.03, 0.03), scale=(0.95, 1.05),
                       interpolation=T.InterpolationMode.BILINEAR),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    ])


def get_val_transforms(img_size: int = 224) -> Callable[[Image.Image], torch.Tensor]:
    return partial(to_tensor, size=img_size)


def _view(crop: Image.Image, size: int, flip: bool, brightness: float) -> torch.Tensor:
    if flip:
        crop = ImageOps.mirror(crop)
    if brightness != 1.0:
        crop = ImageEnhance.Brightness(crop.convert("RGB")).enhance(brightness)
    return to_tensor(crop, size)


def get_tta_transforms(img_size: int = 224) -> list[Callable[[Image.Image], torch.Tensor]]:
    """Eight fixed views: flip and brightness only, because the framing must not change."""
    return [
        partial(_view, size=img_size, flip=flip, brightness=brightness)
        for flip in (False, True)
        for brightness in (1.0, 0.85, 0.93, 1.15)
    ]
