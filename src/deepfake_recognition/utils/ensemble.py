from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from deepfake_recognition.architectures import SUPPORTED_ARCHITECTURES

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler as SklearnScaler
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


DEFAULT_WEIGHTS: dict[str, float] = {arch: 1 / len(SUPPORTED_ARCHITECTURES) for arch in SUPPORTED_ARCHITECTURES}

WEIGHTS_PATH = "checkpoints/ensemble/weights.json"


def _normalise_weights(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        n = len(weights)
        return {k: 1.0 / n for k in weights}
    return {k: v / total for k, v in weights.items()}


class EnsembleScorer:
    STRATEGIES = {"weighted_average", "learned"}

    def __init__(
        self,
        strategy:     Literal["weighted_average", "learned"] = "weighted_average",
        weights:      dict[str, float] | None = None,
        weights_path: str = WEIGHTS_PATH,
    ):
        self.strategy     = strategy
        self.weights_path = weights_path

        self._meta_clf:    object | None       = None
        self._meta_scaler: object | None       = None
        self._feature_order: list[str] | None  = None

        self._weights: dict[str, float] = {}
        self._is_fitted = False

        if weights is not None:
            self._weights  = _normalise_weights(weights)
            self._is_fitted = True
        elif Path(weights_path).exists():
            self._load(weights_path)
        else:
            self._weights  = dict(DEFAULT_WEIGHTS)
            self._is_fitted = True


    def _load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)

        self.strategy = data.get("strategy", self.strategy)

        if self.strategy == "weighted_average":
            self._weights  = data.get("weights", DEFAULT_WEIGHTS)
            self._is_fitted = True

        elif self.strategy == "learned":
            if not _SKLEARN_AVAILABLE:
                raise ImportError("scikit-learn is required for the learned ensemble")

            self._feature_order = data.get("feature_order", [])
            coef   = np.array(data["coef"])
            intercept = float(data["intercept"])

            clf = LogisticRegression()
            clf.coef_      = coef
            clf.intercept_ = np.array([intercept])
            clf.classes_   = np.array([0, 1])
            self._meta_clf = clf

            if "scaler_mean" in data and "scaler_std" in data:
                sc         = SklearnScaler()
                sc.mean_   = np.array(data["scaler_mean"])
                sc.scale_  = np.array(data["scaler_std"])
                sc.var_    = sc.scale_ ** 2
                sc.n_features_in_ = len(sc.mean_)
                self._meta_scaler = sc

            self._is_fitted = True


    def score(
        self,
        member_probs: dict[str, float],
    ) -> dict:
        if not member_probs:
            return self._empty_result()

        if self.strategy == "weighted_average":
            return self._score_weighted(member_probs)
        elif self.strategy == "learned":
            return self._score_learned(member_probs)
        else:
            raise ValueError(f"Unknown strategy: '{self.strategy}'")

    def _score_weighted(self, member_probs: dict[str, float]) -> dict:
        present = {k: v for k, v in self._weights.items() if k in member_probs}
        if not present:
            present = {k: 1.0 for k in member_probs}

        effective = _normalise_weights(present)

        ensemble_p = sum(effective[arch] * member_probs[arch]
                         for arch in effective)

        contributions = {
            arch: round(effective[arch] * member_probs[arch], 4)
            for arch in effective
        }
        disagree = float(np.std(list(member_probs.values()))) if len(member_probs) > 1 else 0.0

        verdict    = "fake" if ensemble_p > 0.5 else "real"
        confidence = max(ensemble_p, 1 - ensemble_p)

        return {
            "ensemble_fake_prob":   round(float(ensemble_p), 4),
            "ensemble_verdict":     verdict,
            "ensemble_confidence":  round(float(confidence), 4),
            "strategy":             "weighted_average",
            "weights_used":         {k: round(v, 4) for k, v in effective.items()},
            "member_contributions": contributions,
            "disagreement":         round(disagree, 4),
            "n_members":            len(effective),
        }

    def _score_learned(self, member_probs: dict[str, float]) -> dict:
        if self._meta_clf is None or self._feature_order is None:
            raise RuntimeError(
                "Learned ensemble not fitted. Run training/fit_ensemble.py first."
            )
        x = np.array([
            member_probs.get(arch, 0.5)
            for arch in self._feature_order
        ], dtype=np.float32).reshape(1, -1)

        if self._meta_scaler is not None:
            x = self._meta_scaler.transform(x)

        ensemble_p  = float(self._meta_clf.predict_proba(x)[0, 1])
        verdict     = "fake" if ensemble_p > 0.5 else "real"
        confidence  = max(ensemble_p, 1 - ensemble_p)
        disagree    = float(np.std(list(member_probs.values()))) if len(member_probs) > 1 else 0.0

        coef = self._meta_clf.coef_[0]
        raw_x = np.array([member_probs.get(a, 0.5) for a in self._feature_order])
        contribs = {
            arch: round(float(abs(coef[i]) * raw_x[i]), 4)
            for i, arch in enumerate(self._feature_order)
            if arch in member_probs
        }

        return {
            "ensemble_fake_prob":   round(ensemble_p, 4),
            "ensemble_verdict":     verdict,
            "ensemble_confidence":  round(float(confidence), 4),
            "strategy":             "learned",
            "weights_used":         {},
            "member_contributions": contribs,
            "disagreement":         round(disagree, 4),
            "n_members":            len([k for k in self._feature_order
                                         if k in member_probs]),
        }

    def combine(self, member_probs: np.ndarray, order: list[str]) -> np.ndarray:
        if self.strategy == "weighted_average":
            weights = _normalise_weights({arch: self._weights[arch] for arch in order})
            return member_probs @ np.array([weights[arch] for arch in order])
        if self._meta_clf is None or self._feature_order is None:
            raise RuntimeError("Learned ensemble not fitted. Run training/fit_ensemble.py first.")
        x = member_probs[:, [order.index(arch) for arch in self._feature_order]]
        if self._meta_scaler is not None:
            x = self._meta_scaler.transform(x)
        return self._meta_clf.predict_proba(x)[:, 1]


    def fit_weighted(
        self,
        weights: dict[str, float],
        save: bool = True,
    ) -> EnsembleScorer:
        self.strategy  = "weighted_average"
        self._weights  = _normalise_weights(weights)
        self._is_fitted = True
        if save:
            self.save()
        return self

    def fit_learned(
        self,
        member_probs_matrix: np.ndarray,
        labels:              np.ndarray,
        feature_order:       list[str],
        save: bool = True,
    ) -> EnsembleScorer:
        if not _SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required: pip install scikit-learn")

        self.strategy        = "learned"
        self._feature_order  = list(feature_order)

        scaler = SklearnScaler()
        X_scaled = scaler.fit_transform(member_probs_matrix)
        self._meta_scaler = scaler

        clf = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        clf.fit(X_scaled, labels)
        self._meta_clf  = clf
        self._is_fitted = True

        if save:
            self.save()
        return self


    def save(self, path: str | None = None) -> None:
        path = path or self.weights_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        data: dict = {"strategy": self.strategy}

        if self.strategy == "weighted_average":
            data["weights"] = self._weights

        elif self.strategy == "learned":
            if self._meta_clf is None:
                raise RuntimeError("Cannot save — meta-classifier not fitted")
            data["feature_order"] = self._feature_order
            data["coef"]          = self._meta_clf.coef_.tolist()
            data["intercept"]     = float(self._meta_clf.intercept_[0])
            if self._meta_scaler is not None:
                data["scaler_mean"] = self._meta_scaler.mean_.tolist()
                data["scaler_std"]  = self._meta_scaler.scale_.tolist()

        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[ensemble] saved → {path}  (strategy={self.strategy})")


    @staticmethod
    def _empty_result() -> dict:
        return {
            "ensemble_fake_prob":   0.5,
            "ensemble_verdict":     "unknown",
            "ensemble_confidence":  0.0,
            "strategy":             "none",
            "weights_used":         {},
            "member_contributions": {},
            "disagreement":         0.0,
            "n_members":            0,
        }

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def active_weights(self) -> dict[str, float]:
        return dict(self._weights)
