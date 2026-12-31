"""Shared fixtures: drawn faces and a tiny model. No real person appears in any test."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Before anything imports the API: tests must never touch the real key and metrics databases,
# and test runs in parallel must not share one.
_DB_DIR = tempfile.TemporaryDirectory(prefix="deeptrace-tests-", ignore_cleanup_errors=True)
os.environ["DEEPTRACE_DB_PATH"] = str(Path(_DB_DIR.name) / "keys.db")
os.environ["METRICS_DB_PATH"] = str(Path(_DB_DIR.name) / "metrics.db")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402

from deepfake_recognition.utils import model_factory  # noqa: E402
from deepfake_recognition.utils.face_pipeline import FacePipeline  # noqa: E402

ARCH = "efficientnet_b0"

torch.set_num_threads(min(4, os.cpu_count() or 1))  # parallel test runs would fight over the CPU


# Centres of the six drawn faces in group_6face.jpg, which the detector finds reliably.
_FACE_CENTRES = [(133, 170), (400, 170), (667, 170), (133, 470), (400, 470), (667, 470)]


def drawn_photo(index: int, fake: bool, size: int = 640) -> Image.Image:
    """A photo-like image with one drawn face. "Fakes" have a faint checked pattern over them."""
    rng = np.random.default_rng(index)
    x, y = _FACE_CENTRES[index % 6]
    canvas = np.full((size, size, 3), 230)
    start = size // 2 - 130
    with Image.open(Path(__file__).parent / "fixtures" / "group_6face.jpg") as group:
        canvas[start:start + 260, start:start + 260] = group.convert("RGB").crop((x - 130, y - 130, x + 130, y + 130))
    canvas = canvas + int(rng.integers(-12, 13)) + rng.integers(-3, 4, canvas.shape)
    if fake:
        cells = (np.indices((size, size)) // 4).sum(axis=0) % 2
        canvas = canvas + cells[..., None] * 16 - 8
    return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))


class TinyNet(nn.Module):
    """Small enough to memorise 20 images in seconds on a CPU."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 7, stride=2), nn.BatchNorm2d(8), nn.ReLU(),
            nn.Conv2d(8, 16, 5, stride=2), nn.BatchNorm2d(16), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        self.classifier = nn.Linear(16 * 16, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


@pytest.fixture
def tiny_factory(monkeypatch):
    """Make the model factory build TinyNet, so checkpoints go through the real loading code."""
    monkeypatch.setattr(model_factory, "build_model", lambda *args, **kwargs: TinyNet())


@pytest.fixture(scope="session")
def faces():
    pipeline = FacePipeline()
    yield pipeline
    pipeline.close()


@pytest.fixture
def toy_video(tmp_path):
    """Writes a short clip that repeats one image."""
    def write(image: Image.Image, name: str = "clip.mp4") -> bytes:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, image.size)
        for _ in range(8):
            writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
        writer.release()
        return path.read_bytes()
    return write
