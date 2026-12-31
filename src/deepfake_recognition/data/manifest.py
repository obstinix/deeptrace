"""Dataset manifests: one CSV per dataset that fixes the label and split of every file.

All code reads the split from here. Nothing splits data at runtime.
"""
from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from deepfake_recognition.labels import FAKE, LABEL_MAP, REAL
from deepfake_recognition.preprocess import to_tensor

COLUMNS = ("path", "label", "source", "video_id", "identity_ids", "split")
SPLITS = ("train", "val", "test")


class LeakageError(ValueError):
    """The same video or person appears in more than one split."""


@dataclass(frozen=True)
class Row:
    path: str  # relative to the data folder, with forward slashes
    label: str  # "real" or "fake"
    source: str
    video_id: str  # for still images, the id of the image
    identity_ids: tuple[str, ...]  # empty when the dataset does not say who is shown
    split: str

    @property
    def target(self) -> int:
        return LABEL_MAP[self.label]


def check_rows(rows: Sequence[Row], allow_identity_overlap: bool = False) -> None:
    """Raise if a row is invalid or if a video or person crosses splits.

    Set allow_identity_overlap only for a protocol that is reported as having it.
    """
    paths: set[str] = set()
    videos: dict[str, str] = {}
    people: dict[str, str] = {}
    for row in rows:
        if row.label not in LABEL_MAP:
            raise ValueError(f"{row.path}: unknown label {row.label!r}")
        if row.split not in SPLITS:
            raise ValueError(f"{row.path}: unknown split {row.split!r}")
        if not row.video_id:
            raise ValueError(f"{row.path}: no video_id")
        if row.path in paths:
            raise ValueError(f"listed twice: {row.path}")
        if Path(row.path).is_absolute() or ".." in Path(row.path).parts:
            raise ValueError(f"path must stay inside the data folder: {row.path}")
        paths.add(row.path)
        if videos.setdefault(row.video_id, row.split) != row.split:
            raise LeakageError(f"video {row.video_id} is in {videos[row.video_id]} and {row.split}")
        if allow_identity_overlap:
            continue
        for person in row.identity_ids:
            if people.setdefault(person, row.split) != row.split:
                raise LeakageError(f"person {person} is in {people[person]} and {row.split}")


def write_manifest(path: str | Path, rows: Iterable[Row], allow_identity_overlap: bool = False) -> None:
    rows = sorted(rows, key=lambda r: r.path)
    check_rows(rows, allow_identity_overlap)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        for r in rows:
            writer.writerow((r.path, r.label, r.source, r.video_id, ";".join(r.identity_ids), r.split))


def read_manifest(path: str | Path, allow_identity_overlap: bool = False) -> list[Row]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, got {reader.fieldnames}")
        rows = [
            Row(r["path"], r["label"], r["source"], r["video_id"],
                tuple(p for p in r["identity_ids"].split(";") if p), r["split"])
            for r in reader
        ]
    check_rows(rows, allow_identity_overlap)
    return rows


class ManifestDataset(Dataset):
    """Face crops of one split. Items are (input tensor, target, row index)."""

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        input_size: int,
        augment: Callable[[Image.Image], Image.Image] | None = None,
        allow_identity_overlap: bool = False,
    ):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        self.manifest = Path(manifest)
        self.dataset_id = self.manifest.stem
        self.data_dir = self.manifest.resolve().parent.parent
        self.input_size = input_size
        self.augment = augment
        self.rows = [r for r in read_manifest(manifest, allow_identity_overlap) if r.split == split]
        if not self.rows:
            raise ValueError(f"{manifest} has no {split} rows")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        # A file that cannot be read is an error. Never replace it with a blank image.
        with Image.open(self.data_dir / row.path) as image:
            crop = image.convert("RGB")
        if self.augment is not None:
            crop = self.augment(crop)
        return to_tensor(crop, self.input_size), row.target, index

    def targets(self) -> np.ndarray:
        return np.array([r.target for r in self.rows], dtype=np.int64)

    def sample_weights(self) -> np.ndarray:
        """Weights that make every class, and every source inside a class, equally likely."""
        keys = [(r.target, r.source) for r in self.rows]
        counts: dict[Any, int] = {}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
        sources = {t: sum(1 for k in counts if k[0] == t) for t in (REAL, FAKE)}
        return np.array([1.0 / (counts[k] * sources[k[0]]) for k in keys])
