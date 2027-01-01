#!/usr/bin/env python3
"""Decide on VALIDATION whether combining the models is worth it.

    python training/fit_ensemble.py --manifest data/manifests/gan140k.csv

Needs a calibrated checkpoint of every model (training/calibrate.py). Uses the half of validation
that did not fit the temperatures, damaged like online pictures. Two ways to combine the calibrated
probabilities are tried, exactly as the API would apply them: the plain mean, and logistic regression
scored on folds it was not fitted on.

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
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from calibrate import DEFAULT_MANIFEST, OnlineLoader, first_half
from deepfake_recognition.architectures import SUPPORTED_ARCHITECTURES
from deepfake_recognition.checkpoint import file_sha256, load_model
from deepfake_recognition.data.manifest import ManifestDataset
from deepfake_recognition.evaluation import compute_metrics, git_state, write_report
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits
from deepfake_recognition.utils.calibration import TemperatureScaler
from deepfake_recognition.utils.ensemble import WEIGHTS_PATH, EnsembleScorer
from evaluate import predict_logits


def paired_difference(labels: np.ndarray, new: np.ndarray, old: np.ndarray, resamples: int = 2000) -> tuple[float, float, float]:
    """Balanced accuracy of new minus old, with a 95% interval from resampling the same images for both."""
    parts = [((new[labels == t] >= 0.5) == (t == FAKE)).astype(float) - ((old[labels == t] >= 0.5) == (t == FAKE)) for t in (REAL, FAKE)]
    rng = np.random.default_rng(0)
    draws = [np.mean([p[rng.integers(0, len(p), len(p))].mean() for p in parts]) for _ in range(resamples)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(np.mean([p.mean() for p in parts])), float(low), float(high)


def probabilities(architecture: str, manifest: Path, device: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Calibrated scores and labels of the second half of validation."""
    path = Path(SUPPORTED_ARCHITECTURES[architecture])
    model, meta = load_model(path, device, architecture=architecture)
    dataset = ManifestDataset(manifest, "val", meta["preprocess"]["input_size"])
    logits = predict_logits(model, dataset, device, loader=OnlineLoader(dataset, 64, 8))
    temperature = TemperatureScaler.load(str(path.parent / "temperature.json"), checkpoint=str(path)).temperature
    second = np.array([not first_half(r.video_id) for r in dataset.rows])
    return p_fake_from_logits(logits[second] / temperature), dataset.targets()[second], file_sha256(path)


def learned_out_of_fold(x: np.ndarray, labels: np.ndarray, order: list[str]) -> np.ndarray:
    """Every picture is scored by a classifier that was fitted without it."""
    scores = np.empty(len(labels))
    for fit, rest in StratifiedKFold(5, shuffle=True, random_state=0).split(x, labels):
        scores[rest] = EnsembleScorer(weights={}).fit_learned(x[fit], labels[fit], order, save=False).combine(x[rest], order)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    members, hashes, labels = {}, {}, np.empty(0)
    for name in SUPPORTED_ARCHITECTURES:
        members[name], labels, hashes[name] = probabilities(name, args.manifest, device)
    order, x = list(members), np.stack(list(members.values()), axis=1)
    equal = EnsembleScorer(weights=dict.fromkeys(order, 1.0))
    scores = {**members, "mean": equal.combine(x, order), "logistic regression": learned_out_of_fold(x, labels, order)}
    results = {n: compute_metrics(labels, s, resamples=300) for n, s in scores.items()}
    single = max(members, key=lambda n: results[n]["balanced_accuracy"])
    combined = max(("mean", "logistic regression"), key=lambda n: results[n]["balanced_accuracy"])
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
    if kept:  # save the combination that was judged, and which checkpoints it belongs to
        if combined == "mean":
            equal.save()
        else:
            EnsembleScorer(weights={}).fit_learned(x, labels, order, save=True)
        path = Path(WEIGHTS_PATH)
        path.write_text(json.dumps({**json.loads(path.read_text()), "checkpoints": hashes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
