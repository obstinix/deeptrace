"""The three outcomes: decided cases must be right often enough, and the zone as small as possible."""
import numpy as np
import pytest
from training.calibrate import first_half, outcome_thresholds
from training.fit_ensemble import paired_difference

from deepfake_recognition.evaluation import outcomes
from deepfake_recognition.labels import FAKE, REAL


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    labels = np.repeat([REAL, FAKE], [8000, 2000])  # unequal on purpose
    return labels, np.clip(rng.normal(0.3 + 0.4 * labels, 0.2), 0, 1)


def test_decided_cases_reach_the_target(scored):
    labels, scores = scored
    low, high = outcome_thresholds(labels, scores, 0.95)
    assert low < 0.5 < high
    result = outcomes(labels, scores, low, high)
    assert result["precision"]["likely_fake"] >= 0.95 and result["precision"]["likely_real"] >= 0.95
    tighter = outcomes(labels, scores, low + 0.02, high - 0.02)["precision"]
    assert tighter["likely_fake"] < 0.95 and tighter["likely_real"] < 0.95
    for group in ("real_images", "fake_images"):
        assert sum(result[group].values()) == pytest.approx(1, abs=1e-5)


def test_an_easy_problem_needs_no_inconclusive_zone():
    labels = np.repeat([REAL, FAKE], 100)
    assert outcome_thresholds(labels, labels * 0.98 + 0.01, 0.95) == (0.5, 0.5)


def test_a_useless_model_decides_nothing():
    labels = np.tile([REAL, FAKE], 500)
    low, high = outcome_thresholds(labels, np.repeat(np.linspace(0.2, 0.8, 500), 2), 0.95)
    assert low <= 0.2 and high >= 0.8


def test_halves_are_stable_and_even():
    halves = [first_half(f"v{i}") for i in range(4000)]
    assert halves == [first_half(f"v{i}") for i in range(4000)] and abs(np.mean(halves) - 0.5) < 0.03


def test_ensemble_must_clearly_beat_the_best_model():
    rng = np.random.default_rng(0)
    labels = np.repeat([REAL, FAKE], 2000)
    right = labels.astype(float)

    def flipped(share):
        out = right.copy()
        wrong = rng.random(len(out)) < share
        out[wrong] = 1 - out[wrong]
        return out

    value, low, _ = paired_difference(labels, flipped(0.02), flipped(0.06))
    assert low > 0 and value == pytest.approx(0.04, abs=0.015)
    _, low, high = paired_difference(labels, flipped(0.05), flipped(0.05))
    assert low < 0 < high
