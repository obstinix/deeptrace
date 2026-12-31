#!/usr/bin/env python3
"""Decide on VALIDATION whether combining the models is worth it.

    python training/fit_ensemble.py --manifest data/manifests/gan140k.csv

Needs a calibrated checkpoint of every model (training/calibrate.py). Uses the half of validation
that did not fit the temperatures, damaged like online pictures. Two ways to combine are tried:
the plain mean of the logits, and logistic regression scored on folds it was not fitted on.

The ensemble is kept only if it clearly beats the best single model: the 95% interval of the paired
difference in balanced accuracy must lie above zero. Writes reports/ensemble/selection_<dataset>.json,
and checkpoints/ensemble/weights.json only if it is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from calibrate import DEFAULT_MANIFEST, OnlineLoader, first_half
from deepfake_recognition.architectures import SUPPORTED_ARCHITECTURES
from deepfake_recognition.checkpoint import file_sha256, load_model
from deepfake_recognition.data.manifest import ManifestDataset
from deepfake_recognition.evaluation import compute_metrics, git_state, write_report
from deepfake_recognition.labels import FAKE, REAL
from deepfake_recognition.utils.calibration import TemperatureScaler
from deepfake_recognition.utils.ensemble import EnsembleScorer
from evaluate import predict_logits


def paired_difference(labels: np.ndarray, new: np.ndarray, old: np.ndarray, resamples: int = 2000) -> tuple[float, float, float]:
    """Balanced accuracy of new minus old, with a 95% interval from resampling the same images for both."""
    parts = [((new[labels == t] >= 0.5) == (t == FAKE)).astype(float) - ((old[labels == t] >= 0.5) == (t == FAKE)) for t in (REAL, FAKE)]
    rng = np.random.default_rng(0)
    draws = [np.mean([p[rng.integers(0, len(p), len(p))].mean() for p in parts]) for _ in range(resamples)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(np.mean([p.mean() for p in parts])), float(low), float(high)


def margins(architecture: str, manifest: Path, device: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Calibrated logit margins (fake minus real) and labels of the second half of validation."""
    path = Path(SUPPORTED_ARCHITECTURES[architecture])
    model, meta = load_model(path, device, architecture=architecture)
    dataset = ManifestDataset(manifest, "val", meta["preprocess"]["input_size"])
    logits = predict_logits(model, dataset, device, loader=OnlineLoader(dataset, 64, 8))
    temperature = TemperatureScaler.load(str(path.parent / "temperature.json"), checkpoint=str(path)).temperature
    second = np.array([not first_half(r.video_id) for r in dataset.rows])
    return (logits[second, FAKE] - logits[second, REAL]) / temperature, dataset.targets()[second], file_sha256(path)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    members, hashes, labels = {}, {}, np.empty(0)
    for name in SUPPORTED_ARCHITECTURES:
        members[name], labels, hashes[name] = margins(name, args.manifest, device)
    x = np.stack(list(members.values()), axis=1)
    learner = make_pipeline(StandardScaler(), LogisticRegression())
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = {**{n: sigmoid(m) for n, m in members.items()}, "mean of logits": sigmoid(x.mean(axis=1)),
              "logistic regression": cross_val_predict(learner, x, labels, cv=folds, method="predict_proba")[:, FAKE]}
    results = {n: compute_metrics(labels, s, resamples=300) for n, s in scores.items()}
    single = max(members, key=lambda n: results[n]["balanced_accuracy"])
    combined = max(("mean of logits", "logistic regression"), key=lambda n: results[n]["balanced_accuracy"])
    difference, low, high = paired_difference(labels, scores[combined], scores[single])
    kept = low > 0
    keys = ("balanced_accuracy", "auc", "recall", "false_positive_rate")
    report = {
        "dataset": args.manifest.stem, "split": "val, second half, damaged like online pictures", "images": len(labels),
        "git": git_state(ROOT), "checkpoints": hashes,
        "results": {n: {k: r[k] for k in keys} for n, r in results.items()},
        "best_single": single, "best_combination": combined,
        "difference_in_balanced_accuracy": {"value": round(difference, 6), "confidence_95": [round(low, 6), round(high, 6)]},
        "kept": bool(kept),
    }
    write_report(ROOT / "reports" / "ensemble" / f"selection_{args.manifest.stem}.json", report)
    print(json.dumps(report, indent=2))
    if kept:
        # The API combines calibrated probabilities, so fit on those
        EnsembleScorer(strategy="learned").fit_learned(sigmoid(x), labels, list(members), save=True)


if __name__ == "__main__":
    main()
