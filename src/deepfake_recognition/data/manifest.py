"""Dataset manifests: one CSV per dataset that fixes the label and split of every file.

All code reads the split from here. Nothing splits data at runtime.
"""
from __future__ import annotations

import csv
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from deepfake_recognition.data.augment import augment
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
        allow_identity_overlap: bool = False,
    ):
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}")
        self.manifest = Path(manifest)
        self.dataset_id = self.manifest.stem
        self.data_dir = self.manifest.resolve().parent.parent
        self.input_size = input_size
        self.rows = [r for r in read_manifest(manifest, allow_identity_overlap) if r.split == split]
        if not self.rows:
            raise ValueError(f"{manifest} has no {split} rows")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        return to_tensor(self.crop(index), self.input_size), self.rows[index].target, index

    def crop(self, index: int) -> np.ndarray:
        """The stored crop. A file that cannot be read is an error, never a blank image."""
        with Image.open(self.data_dir / self.rows[index].path) as image:
            return np.asarray(image.convert("RGB"))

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


class CropLoader:
    """Batches of uint8 crops, read and augmented by threads.

    Threads instead of DataLoader processes: on Windows every process that imports PyTorch takes
    over 2 GB and seconds to start, and nearly all the work here happens outside Python's lock.
    Batches come in the order of keys, and no global random state is used.
    """

    def __init__(self, dataset: ManifestDataset, batch_size: int, threads: int = 8, drop_last: bool = False,
                 augmentation: dict[str, dict[str, Any]] | None = None, seed: int = 0):
        self.dataset, self.batch_size, self.threads = dataset, batch_size, threads
        self.drop_last, self.augmentation, self.seed = drop_last, augmentation, seed

    def crop(self, epoch: int, index: int) -> np.ndarray:
        """With augmentation, the same (epoch, index) always gives the same picture."""
        crop = self.dataset.crop(index)
        if self.augmentation is None:
            return crop
        return augment(crop, np.random.default_rng((self.seed, epoch, index)), self.augmentation)

    def _batch(self, epoch: int, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        crops = np.stack([self.crop(epoch, i) for i in indices])
        targets = [self.dataset.rows[i].target for i in indices]
        return torch.from_numpy(crops), torch.tensor(targets, dtype=torch.int64)

    def batches(self, indices: Sequence[int], epoch: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        parts = [indices[i:i + self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.drop_last and parts and len(parts[-1]) < self.batch_size:
            parts.pop()
        if not self.threads:
            yield from (self._batch(epoch, part) for part in parts)
            return
        pool, queue = ThreadPoolExecutor(self.threads), deque()
        try:
            for part in parts:
                queue.append(pool.submit(self._batch, epoch, part))
                if len(queue) > self.threads + 2:
                    yield queue.popleft().result()
            while queue:
                yield queue.popleft().result()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
