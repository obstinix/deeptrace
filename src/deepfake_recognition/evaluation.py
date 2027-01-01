"""Metrics and evaluation reports.

Every published number comes from a report that this module writes. The positive
class is fake, so recall is the true positive rate. A case is called fake when p_fake >= threshold.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits
from deepfake_recognition.utils.calibration import expected_calibration_error

RESAMPLES = 1000
INTERVAL_METRICS = (
    "balanced_accuracy", "accuracy", "auc", "equal_error_rate", "precision", "recall", "f1",
    "false_positive_rate", "true_negative_rate", "false_negative_rate",
    "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr", "fpr_at_95pct_tpr",
)


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


class _Scored:
    """Scores sorted once, so each bootstrap resample only needs new weights."""

    def __init__(self, labels: np.ndarray, scores: np.ndarray, threshold: float):
        self.order = np.argsort(-scores, kind="stable")
        ordered = scores[self.order]
        self.fake = labels[self.order] == FAKE
        self.ends = np.append(np.flatnonzero(np.diff(ordered)), len(ordered) - 1)  # last item of each tie
        self.called_fake = ordered >= threshold

    def metrics(self, weights: np.ndarray) -> dict[str, float]:
        w = weights[self.order]
        fakes, reals = w[self.fake].sum(), w[~self.fake].sum()
        tp, fp = w[self.fake & self.called_fake].sum(), w[~self.fake & self.called_fake].sum()
        recall, precision = _ratio(tp, fakes), _ratio(tp, tp + fp)
        specificity = _ratio(reals - fp, reals)
        out = {
            "balanced_accuracy": (recall + specificity) / 2,
            "accuracy": _ratio(tp + reals - fp, fakes + reals),
            "precision": precision,
            "recall": recall,
            "f1": _ratio(2 * tp, 2 * tp + fp + fakes - tp),
            "false_positive_rate": 1 - specificity,
            "true_negative_rate": specificity,
            "false_negative_rate": 1 - recall,
            **dict.fromkeys(("auc", "equal_error_rate", "tpr_at_1pct_fpr", "tpr_at_0.1pct_fpr", "fpr_at_95pct_tpr"),
                            float("nan")),
        }
        if fakes and reals:
            tpr = np.concatenate([[0.0], np.cumsum(w * self.fake)[self.ends] / fakes])
            fpr = np.concatenate([[0.0], np.cumsum(w * ~self.fake)[self.ends] / reals])
            out["auc"] = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
            # The best real threshold that keeps the limit. No interpolation between thresholds.
            out["tpr_at_1pct_fpr"] = float(tpr[fpr <= 0.01].max())
            out["tpr_at_0.1pct_fpr"] = float(tpr[fpr <= 0.001].max())
            out["fpr_at_95pct_tpr"] = float(fpr[tpr >= 0.95 - 1e-12].min())
            # Where the false alarm rate meets the miss rate, between two ROC points.
            gap = fpr - (1 - tpr)
            i = int(np.argmax(gap >= 0))
            step = gap[i] - gap[i - 1]
            t = -gap[i - 1] / step if step else 0.0
            out["equal_error_rate"] = float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))
        return out


def _clean(value: float) -> float | None:
    return None if np.isnan(value) else round(float(value), 6)


def compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray | None = None,
    threshold: float = 0.5,
    resamples: int = RESAMPLES,
    seed: int = 0,
) -> dict[str, Any]:
    """All metrics for p_fake scores. The 95% intervals resample whole groups (videos or images)."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if len(labels) != len(scores) or not len(labels):
        raise ValueError("labels and scores must have the same length, above zero")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    if not np.isin(labels, (REAL, FAKE)).all():
        raise ValueError("labels must be 0 (real) or 1 (fake)")

    scored = _Scored(labels, scores, threshold)
    point = scored.metrics(np.ones(len(labels)))
    _, group_index = np.unique(np.arange(len(labels)) if groups is None else groups, return_inverse=True)
    n_groups = int(group_index.max()) + 1
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in INTERVAL_METRICS}
    for _ in range(resamples):
        picks = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        sample = scored.metrics(picks[group_index].astype(np.float64))
        for key in INTERVAL_METRICS:
            draws[key].append(sample[key])

    called = scores >= threshold
    is_fake = labels == FAKE
    intervals = {}
    for key, values in draws.items():
        finite = np.array(values)[np.isfinite(values)]
        intervals[key] = [round(float(q), 6) for q in np.percentile(finite, [2.5, 97.5])] if len(finite) else None
    return {
        "counts": {"real": int((~is_fake).sum()), "fake": int(is_fake.sum())},
        "threshold": threshold,
        **{k: _clean(point[k]) for k in INTERVAL_METRICS},
        "calibration_error": expected_calibration_error(scores, is_fake.astype(int))[0],
        "confusion_matrix": {
            "real_called_real": int((~is_fake & ~called).sum()),
            "real_called_fake": int((~is_fake & called).sum()),
            "fake_called_real": int((is_fake & ~called).sum()),
            "fake_called_fake": int((is_fake & called).sum()),
        },
        "confidence_95": intervals,
        "bootstrap": {"unit": "image" if groups is None else "video", "groups": n_groups, "resamples": resamples, "seed": seed},
    }


def outcomes(labels: np.ndarray, scores: np.ndarray, real_below: float, fake_above: float) -> dict[str, Any]:
    """How the three outcomes work out. Precision counts real and fake as equally common."""
    fake, real = scores >= fake_above, scores < real_below
    def share(mask): return round(float(mask.mean()), 6)
    precision = {}
    for name, called, truth in (("likely_fake", fake, FAKE), ("likely_real", real, REAL)):
        right, wrong = called[labels == truth].mean(), called[labels != truth].mean()
        precision[name] = round(float(right / (right + wrong)), 6) if right + wrong else None
    return {
        "precision": precision,
        "real_images": {"likely_real": share(real[labels == REAL]), "likely_fake": share(fake[labels == REAL]),
                        "inconclusive": share(~(fake | real)[labels == REAL])},
        "fake_images": {"likely_real": share(real[labels == FAKE]), "likely_fake": share(fake[labels == FAKE]),
                        "inconclusive": share(~(fake | real)[labels == FAKE])},
    }


def video_scores(logits: np.ndarray, labels: np.ndarray, videos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the frame logits of each video. Returns (labels, p_fake), one per video."""
    _, first, index = np.unique(videos, return_index=True, return_inverse=True)
    if not (labels == labels[first][index]).all():
        raise ValueError("a video has frames with different labels")
    totals = np.zeros((len(first), 2))
    np.add.at(totals, index, logits)
    return labels[first], p_fake_from_logits(totals / np.bincount(index)[:, None])


def roc_points(labels: np.ndarray, scores: np.ndarray, limit: int = 200) -> dict[str, list[float]]:
    """A thinned ROC curve for the website."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels == FAKE, scores)
    keep = np.unique(np.linspace(0, len(fpr) - 1, min(limit, len(fpr))).round().astype(int))
    return {
        "false_positive_rate": fpr[keep].round(6).tolist(),
        "true_positive_rate": tpr[keep].round(6).tolist(),
        "threshold": np.clip(thresholds[keep], 0, 1).round(6).tolist(),
    }


def git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "-uno"))}


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
