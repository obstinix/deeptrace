"""Saving and loading model checkpoints.

A checkpoint carries its label order and its preprocessing. Loading refuses files
that lack them, that disagree with the current code, or that have missing weights.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from deepfake_recognition.labels import LABEL_MAP
from deepfake_recognition.preprocess import PARAMS
from deepfake_recognition.utils import model_factory

REQUIRED_KEYS = ("architecture", "label_map", "preprocess", "model_state_dict")


class CheckpointError(RuntimeError):
    """The checkpoint cannot be used. The message says why."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_checkpoint(path: str | Path, model: nn.Module, architecture: str, **extra: Any) -> None:
    """Write the file in one step, so a crash cannot leave half a checkpoint."""
    clash = set(extra) & set(REQUIRED_KEYS)
    if clash:
        raise ValueError(f"reserved checkpoint keys: {sorted(clash)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    torch.save(
        {
            "architecture": architecture,
            "label_map": dict(LABEL_MAP),
            "preprocess": {**PARAMS, "input_size": model_factory.IMAGE_SIZES[architecture]},
            "model_state_dict": model.state_dict(),
            **extra,
        },
        partial,
    )
    os.replace(partial, path)


def read_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    """Read a checkpoint and check its label order and preprocessing."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"checkpoint not found: {path}")
    with open(path, "rb") as f:
        if f.read(40).startswith(b"version https://git-lfs"):
            raise CheckpointError(f"{path} is a Git LFS pointer, not the weights. Run: git lfs pull")
    try:
        data = torch.load(path, map_location=device, weights_only=True)
    except Exception as error:
        raise CheckpointError(f"could not read {path}: {error}") from error

    missing = [k for k in REQUIRED_KEYS if not isinstance(data, dict) or k not in data]
    if missing:
        raise CheckpointError(
            f"{path} has no {', '.join(missing)}. It was made before checkpoints recorded their "
            "label order and preprocessing, so its scores cannot be trusted. Retrain the model."
        )
    if data["label_map"] != LABEL_MAP:
        raise CheckpointError(f"{path} uses labels {data['label_map']}, but this code uses {LABEL_MAP}")
    saved = {k: v for k, v in data["preprocess"].items() if k != "input_size"}
    if saved != PARAMS:
        changed = sorted(k for k in saved.keys() | PARAMS.keys() if saved.get(k) != PARAMS.get(k))
        raise CheckpointError(
            f"{path} was trained with different preprocessing (changed: {', '.join(changed)}). "
            "Retrain it, or restore the matching preprocess.json."
        )
    return data


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    architecture: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Return the model in eval mode and the rest of the checkpoint."""
    data = read_checkpoint(path, device)
    if architecture is not None and data["architecture"] != architecture:
        raise CheckpointError(f"{path} holds a {data['architecture']} model, not {architecture}")
    model = model_factory.build_model(data["architecture"])
    try:
        model.load_state_dict(data.pop("model_state_dict"), strict=True)
    except RuntimeError as error:
        raise CheckpointError(f"{path} does not match its architecture: {error}") from error
    return model.to(device).eval(), data
