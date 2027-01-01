#!/usr/bin/env python3
"""Evaluate a checkpoint on one split of a manifest and write a JSON report.

    python training/evaluate.py --checkpoint checkpoints/efficientnet_b0/best.pth \
        --manifest data/manifests/gan140k.csv --protocol standard

Writes reports/<model>/<dataset>_<protocol>.json. The dataset name comes from the manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.architectures import SUPPORTED_ARCHITECTURES
from deepfake_recognition.checkpoint import file_sha256, load_model
from deepfake_recognition.data.manifest import CropLoader, ManifestDataset
from deepfake_recognition.evaluation import (
    RESAMPLES,
    compute_metrics,
    git_state,
    outcomes,
    roc_points,
    video_scores,
    write_report,
)
from deepfake_recognition.labels import REAL, p_fake_from_logits
from deepfake_recognition.preprocess import to_input_batch
from deepfake_recognition.utils.ensemble import EnsembleScorer


@torch.no_grad()
def predict_logits(model: torch.nn.Module, dataset: ManifestDataset, device: str,
                   batch_size: int = 64, threads: int = 8, loader: CropLoader | None = None) -> np.ndarray:
    """Logits for every row, in manifest order. A custom loader may change the crops first."""
    loader = loader or CropLoader(dataset, batch_size, threads)
    return np.concatenate([
        model(to_input_batch(crops.to(device), dataset.input_size)).float().cpu().numpy()
        for crops, _ in loader.batches(range(len(dataset)))
    ])


def calibration_settings(checkpoint: Path, sha256: str) -> dict:
    """Temperature and thresholds saved next to the checkpoint, if they were fitted on exactly this one."""
    found = {}
    for name in ("temperature", "thresholds"):
        path = checkpoint.parent / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        found[name] = data if data.get("checkpoint_sha256") == sha256 else {}
    limits = found["thresholds"]
    return {
        "temperature": found["temperature"].get("temperature", 1.0),
        "thresholds": {k: limits[k] for k in ("real_below", "fake_above")} if limits else None,
    }


def evaluate(checkpoint: Path, manifest: Path, protocol: str, split: str = "test", device: str = "cpu",
             threshold: float = 0.5, batch_size: int = 64, threads: int = 8, resamples: int = RESAMPLES,
             allow_identity_overlap: bool = False) -> dict:
    model, meta = load_model(checkpoint, device)
    dataset = ManifestDataset(manifest, split, meta["preprocess"]["input_size"],
                              allow_identity_overlap=allow_identity_overlap)
    sha256 = file_sha256(checkpoint)
    settings = calibration_settings(checkpoint, sha256)
    logits = predict_logits(model, dataset, device, batch_size, threads) / settings["temperature"]
    labels, scores = dataset.targets(), p_fake_from_logits(logits)
    videos = np.array([r.video_id for r in dataset.rows])
    has_videos = len(np.unique(videos)) < len(videos)
    report = {
        "model": meta["architecture"],
        "dataset": dataset.dataset_id,
        "protocol": protocol,
        "split": split,
        "identity_overlap_allowed": allow_identity_overlap,
        "checkpoint_sha256": sha256,
        "temperature": settings["temperature"],
        "manifest_sha256": file_sha256(manifest),
        "git": git_state(ROOT),
        ("frame_level" if has_videos else "image_level"): {
            **compute_metrics(labels, scores, videos if has_videos else None, threshold, resamples),
            "roc": roc_points(labels, scores),
        },
    }
    if settings["thresholds"]:
        report["outcomes"] = {**settings["thresholds"], **outcomes(labels, scores, **settings["thresholds"])}
    if has_videos:
        video_labels, per_video = video_scores(logits, labels, videos)
        report["video_level"] = {
            **compute_metrics(video_labels, per_video, np.arange(len(per_video)), threshold, resamples),
            "roc": roc_points(video_labels, per_video),
        }
    report.update(by_source(dataset, labels, scores, threshold))
    return report


def by_source(dataset: ManifestDataset, labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """How often each kind of picture was called fake, if there are several kinds."""
    sources = sorted({(r.label, r.source) for r in dataset.rows})
    if len(sources) <= 2:
        return {}
    source = np.array([r.source for r in dataset.rows])
    return {"called_fake_by_source": {
        name: {"label": label, "images": int((source == name).sum()),
               "called_fake": round(float((scores[source == name] >= threshold).mean()), 6),
               **({} if label == "real" else {"auc_against_all_real": round(float(roc_auc_score(
                   labels[(source == name) | (labels == REAL)], scores[(source == name) | (labels == REAL)])), 6)})}
        for label, name in sources
    }}


def evaluate_ensemble(weights: Path, manifest: Path, protocol: str, split: str = "test", device: str = "cpu",
                      threshold: float = 0.5, resamples: int = RESAMPLES) -> dict:
    """The combination that training/fit_ensemble.py kept, on single pictures, with the checkpoints it was fitted for."""
    saved, members, labels, dataset = json.loads(weights.read_text(encoding="utf-8")), {}, np.empty(0), None
    for name, sha256 in saved["checkpoints"].items():
        checkpoint = ROOT / SUPPORTED_ARCHITECTURES[name]
        if file_sha256(checkpoint) != sha256:
            raise ValueError(f"{checkpoint} is not the checkpoint that the ensemble was fitted for")
        model, meta = load_model(checkpoint, device, architecture=name)
        dataset = ManifestDataset(manifest, split, meta["preprocess"]["input_size"])
        logits = predict_logits(model, dataset, device) / calibration_settings(checkpoint, sha256)["temperature"]
        members[name], labels = p_fake_from_logits(logits), dataset.targets()
    if dataset is None:
        raise ValueError(f"{weights} names no checkpoints")
    scores = EnsembleScorer(weights_path=str(weights)).combine(np.stack(list(members.values()), axis=1), list(members))
    return {
        "model": "ensemble", "dataset": dataset.dataset_id, "protocol": protocol, "split": split,
        "checkpoint_sha256": saved["checkpoints"], "strategy": saved["strategy"],
        "manifest_sha256": file_sha256(manifest), "git": git_state(ROOT),
        "image_level": {**compute_metrics(labels, scores, None, threshold, resamples), "roc": roc_points(labels, scores)},
        **by_source(dataset, labels, scores, threshold),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint", type=Path)
    model.add_argument("--ensemble", type=Path, metavar="WEIGHTS", help="checkpoints/ensemble/weights.json")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", required=True, help="for example: standard, protocol_a, protocol_b")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--allow-identity-overlap", action="store_true", help="only for protocol B, which has it by design")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ensemble:
        report = evaluate_ensemble(args.ensemble, args.manifest, args.protocol, args.split, device, args.threshold)
    else:
        report = evaluate(args.checkpoint, args.manifest, args.protocol, args.split, device, args.threshold,
                          args.batch_size, args.threads, allow_identity_overlap=args.allow_identity_overlap)
    suffix = "" if args.split == "test" else f"_{args.split}"
    path = args.out / report["model"] / f"{report['dataset']}_{args.protocol}{suffix}.json"
    write_report(path, report)
    print(f"report written to {path}")


if __name__ == "__main__":
    main()
