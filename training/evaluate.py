#!/usr/bin/env python3
"""Evaluate a checkpoint on one split of a manifest and write a JSON report.

    python training/evaluate.py --checkpoint checkpoints/efficientnet_b0/best.pth \
        --manifest data/manifests/gan140k.csv --protocol standard

Writes reports/<model>/<dataset>_<protocol>.json. The dataset name comes from the manifest.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import file_sha256, load_model  # noqa: E402
from deepfake_recognition.data.manifest import ManifestDataset  # noqa: E402
from deepfake_recognition.evaluation import (  # noqa: E402
    RESAMPLES,
    compute_metrics,
    git_state,
    roc_points,
    video_scores,
    write_report,
)
from deepfake_recognition.labels import p_fake_from_logits  # noqa: E402


@torch.no_grad()
def predict_logits(model: torch.nn.Module, dataset: ManifestDataset, device: str,
                   batch_size: int = 64, workers: int = 0) -> np.ndarray:
    """Logits for every row, in manifest order."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=device == "cuda")
    return np.concatenate([model(x.to(device)).float().cpu().numpy() for x, _, _ in loader])


def evaluate(checkpoint: Path, manifest: Path, protocol: str, split: str = "test", device: str = "cpu",
             threshold: float = 0.5, batch_size: int = 64, workers: int = 0, resamples: int = RESAMPLES,
             allow_identity_overlap: bool = False) -> dict:
    model, meta = load_model(checkpoint, device)
    dataset = ManifestDataset(manifest, split, meta["preprocess"]["input_size"],
                              allow_identity_overlap=allow_identity_overlap)
    logits = predict_logits(model, dataset, device, batch_size, workers)
    labels, scores = dataset.targets(), p_fake_from_logits(logits)
    videos = np.array([r.video_id for r in dataset.rows])
    has_videos = len(np.unique(videos)) < len(videos)
    report = {
        "model": meta["architecture"],
        "dataset": dataset.dataset_id,
        "protocol": protocol,
        "split": split,
        "identity_overlap_allowed": allow_identity_overlap,
        "checkpoint_sha256": file_sha256(checkpoint),
        "manifest_sha256": file_sha256(manifest),
        "git": git_state(ROOT),
        ("frame_level" if has_videos else "image_level"): {
            **compute_metrics(labels, scores, videos if has_videos else None, threshold, resamples),
            "roc": roc_points(labels, scores),
        },
    }
    if has_videos:
        video_labels, per_video = video_scores(logits, labels, videos)
        report["video_level"] = {
            **compute_metrics(video_labels, per_video, np.arange(len(per_video)), threshold, resamples),
            "roc": roc_points(video_labels, per_video),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", required=True, help="for example: standard, protocol_a, protocol_b")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--allow-identity-overlap", action="store_true", help="only for protocol B, which has it by design")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    report = evaluate(args.checkpoint, args.manifest, args.protocol, args.split,
                      "cuda" if torch.cuda.is_available() else "cpu", args.threshold,
                      args.batch_size, args.workers, allow_identity_overlap=args.allow_identity_overlap)
    suffix = "" if args.split == "test" else f"_{args.split}"
    path = args.out / report["model"] / f"{report['dataset']}_{args.protocol}{suffix}.json"
    write_report(path, report)
    print(f"report written to {path}")


if __name__ == "__main__":
    main()
