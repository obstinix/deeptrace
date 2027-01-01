import tempfile
from pathlib import Path

import numpy as np
import torch

from deepfake_recognition.utils.calibration import (
    TemperatureScaler,
    expected_calibration_error,
)


def test_ece_perfect_calibration():
    probs = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    ece, bins = expected_calibration_error(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0
    assert len(bins) > 0


def test_ece_worst_calibration():
    probs = np.array([1.0, 1.0, 1.0, 1.0])
    labels = np.array([0, 0, 0, 0])
    ece, bins = expected_calibration_error(probs, labels, n_bins=5)
    assert abs(ece - 1.0) < 1e-4


def test_temperature_scaler_fit_and_apply():
    logits = np.array([
        [-2.0,  2.0],
        [ 3.0, -3.0],
        [-4.0,  4.0],
        [ 5.0, -5.0],
        [-1.0,  1.0],
        [ 2.0, -2.0],
    ], dtype=np.float32)
    labels = np.array([0, 0, 1, 1, 0, 1])

    scaler = TemperatureScaler()
    scaler.fit(logits, labels, verbose=False)

    assert scaler.temperature > 0.0

    logits_tensor = torch.tensor(logits, dtype=torch.float32)
    calibrated_probs = scaler.calibrate(logits_tensor)

    assert torch.allclose(calibrated_probs.sum(dim=1), torch.ones(len(logits)))

    raw_preds = logits_tensor.argmax(dim=1)
    cal_preds = calibrated_probs.argmax(dim=1)
    assert torch.equal(raw_preds, cal_preds)


def test_temperature_scaler_save_load():
    scaler = TemperatureScaler(temperature=2.5)
    scaler._fit_meta = {
        "n_val_samples": 100,
        "temperature": 2.5,
        "pre_ece": 0.35,
        "post_ece": 0.05,
        "ece_improvement": 0.30,
        "fit_time_ms": 12.0,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "temperature.json"
        scaler.save(str(json_path))

        loaded = TemperatureScaler.load(str(json_path))
        assert loaded.temperature == 2.5
        assert loaded.is_fitted
        assert loaded.ece_improvement == 0.30
