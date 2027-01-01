from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from deepfake_recognition.labels import FAKE


def expected_calibration_error(
    probs:  np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list]:
    bin_edges   = np.linspace(0.0, 1.0, n_bins + 1)
    n_samples   = len(probs)
    ece         = 0.0
    bin_records = []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue

        bin_probs  = probs[mask]
        bin_labels = labels[mask]
        bin_conf   = float(bin_probs.mean())
        bin_acc    = float(bin_labels.mean())
        bin_n      = int(mask.sum())

        ece += (bin_n / n_samples) * abs(bin_acc - bin_conf)

        bin_records.append({
            "bin_lo":       round(lo, 4),
            "bin_hi":       round(hi, 4),
            "n_samples":    bin_n,
            "mean_conf":    round(bin_conf, 4),
            "mean_acc":     round(bin_acc,  4),
            "gap":          round(abs(bin_acc - bin_conf), 4),
        })

    return round(float(ece), 6), bin_records


class TemperatureScaler:
    DEFAULT_T = 1.0

    def __init__(self, temperature: float = DEFAULT_T):
        self.temperature = float(temperature)
        self._fit_meta: dict = {}


    def fit(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        fake_class_idx: int = FAKE,
        verbose: bool = True,
    ) -> TemperatureScaler:
        assert logits.ndim == 2 and logits.shape[1] == 2, \
            f"Expected logits of shape (N, 2), got {logits.shape}"
        assert len(logits) == len(labels), \
            f"logits/labels length mismatch: {len(logits)} vs {len(labels)}"

        t0 = time.perf_counter()
        n  = len(logits)

        pre_probs = self._apply_temperature(logits, self.DEFAULT_T)[:, fake_class_idx]
        pre_ece, pre_bins = expected_calibration_error(pre_probs, labels == fake_class_idx)

        if verbose:
            print(f"[calibration] fitting on {n} validation samples …")
            print(f"[calibration] pre-calibration  ECE = {pre_ece:.5f}")

        def nll_grad(log_t: np.ndarray) -> tuple[float, np.ndarray]:
            T_val   = float(np.exp(log_t[0]))
            t_torch = torch.tensor([T_val], requires_grad=True, dtype=torch.float64)
            lg      = torch.tensor(logits, dtype=torch.float64)
            lb      = torch.tensor(labels, dtype=torch.long)

            scaled  = lg / t_torch
            loss    = F.cross_entropy(scaled.float(), lb)
            loss.backward()

            grad_T   = t_torch.grad.item()
            grad_logT = grad_T * T_val
            return float(loss.item()), np.array([grad_logT])

        result = minimize(
            nll_grad,
            x0=np.array([0.0]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200, "ftol": 1e-9},
        )

        self.temperature = float(np.exp(result.x[0]))

        post_probs = self._apply_temperature(logits, self.temperature)[:, fake_class_idx]
        post_ece, post_bins = expected_calibration_error(post_probs, labels == fake_class_idx)

        elapsed = (time.perf_counter() - t0) * 1000
        if verbose:
            print(f"[calibration] temperature      T = {self.temperature:.4f}")
            print(f"[calibration] post-calibration ECE = {post_ece:.5f}  "
                  f"(diff = {post_ece - pre_ece:+.5f})")
            print(f"[calibration] fit time: {elapsed:.0f}ms")

        self._fit_meta = {
            "n_val_samples":   n,
            "temperature":     round(self.temperature, 6),
            "pre_ece":         pre_ece,
            "post_ece":        post_ece,
            "ece_improvement": round(pre_ece - post_ece, 6),
            "pre_bins":        pre_bins,
            "post_bins":       post_bins,
            "fit_time_ms":     round(elapsed, 1),
            "converged":       bool(result.success),
            "nll_final":       round(float(result.fun), 6),
        }

        return self


    @staticmethod
    def _apply_temperature(
        logits: np.ndarray,
        T:      float,
    ) -> np.ndarray:
        scaled = logits / T
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp     = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def calibrate(
        self,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        return torch.softmax(logits / self.temperature, dim=1)


    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "temperature": self.temperature,
            "fit_meta":    self._fit_meta,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[calibration] saved to {path}  (T={self.temperature:.4f})")

    @classmethod
    def load(cls, path: str, checkpoint: str | None = None) -> TemperatureScaler:
        with open(path) as f:
            data = json.load(f)
        if checkpoint is not None:
            from deepfake_recognition.checkpoint import file_sha256
            if data.get("checkpoint_sha256") != file_sha256(checkpoint):
                raise ValueError(f"{path} was not fitted on {checkpoint}. Run training/calibrate.py again.")
        scaler = cls(temperature=data["temperature"])
        scaler._fit_meta = data.get("fit_meta", {})
        return scaler

    @property
    def is_fitted(self) -> bool:
        return bool(self._fit_meta)

    @property
    def ece_improvement(self) -> float | None:
        return self._fit_meta.get("ece_improvement")
