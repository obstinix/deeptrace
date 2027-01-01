"""Metrics agree with scikit-learn, and reports name what they measured."""
import json

import numpy as np
import pytest
from sklearn import metrics as sk
from training.evaluate import evaluate

from deepfake_recognition.checkpoint import file_sha256, save_checkpoint
from deepfake_recognition.data.manifest import Row, write_manifest
from deepfake_recognition.evaluation import compute_metrics, video_scores, write_report
from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.preprocess import save_crop
from tests.conftest import ARCH, TinyNet, drawn_photo


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 600)
    return labels, np.round(np.clip(rng.normal(0.35 + 0.3 * labels, 0.2), 0, 1), 2)  # rounding makes ties


def test_matches_scikit_learn(scores):
    labels, p = scores
    ours, called = compute_metrics(labels, p, resamples=20), p >= 0.5
    for key, expected in {
        "auc": sk.roc_auc_score(labels, p), "accuracy": sk.accuracy_score(labels, called),
        "balanced_accuracy": sk.balanced_accuracy_score(labels, called),
        "precision": sk.precision_score(labels, called), "recall": sk.recall_score(labels, called),
        "f1": sk.f1_score(labels, called),
    }.items():
        assert ours[key] == pytest.approx(expected, abs=1e-5), key
    fpr, tpr, _ = sk.roc_curve(labels, p, drop_intermediate=False)
    grid = np.linspace(0, 1, 100001)
    miss = 1 - np.interp(grid, fpr, tpr)
    assert ours["equal_error_rate"] == pytest.approx(grid[np.argmin(np.abs(miss - grid))], abs=1e-3)
    assert list(ours["confusion_matrix"].values()) == sk.confusion_matrix(labels, called).ravel().tolist()


def test_perfect_and_reversed_scores():
    labels = np.array([0, 0, 1, 1])
    good, bad = (compute_metrics(labels, s, resamples=5) for s in (np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.9, 0.8, 0.2, 0.1])))
    assert (good["auc"], good["equal_error_rate"]) == (1.0, 0.0)
    assert (bad["auc"], bad["equal_error_rate"]) == (0.0, 1.0)


def test_operating_points():
    labels = np.repeat([0, 1], 1000)
    scores = np.concatenate([np.linspace(0, 0.5, 1000), np.linspace(0.4, 1, 1000)])
    m = compute_metrics(labels, scores, resamples=5)
    reals, fakes = np.sort(scores[:1000])[::-1], scores[1000:]
    # At most 10 and 1 false alarms in 1000 reals
    assert m["tpr_at_1pct_fpr"] == pytest.approx((fakes > reals[10]).mean(), abs=2e-3)
    assert m["tpr_at_0.1pct_fpr"] == pytest.approx((fakes > reals[1]).mean(), abs=2e-3)
    assert m["fpr_at_95pct_tpr"] == pytest.approx((scores[:1000] >= np.sort(fakes)[50]).mean(), abs=2e-3)
    assert m["false_positive_rate"] == pytest.approx(1 - m["true_negative_rate"])
    assert m["false_negative_rate"] == pytest.approx(1 - m["recall"])


def test_intervals_resample_videos_not_frames(scores):
    """Copies of the same frame add no information, so they must not narrow the interval."""
    labels, p = scores
    groups = np.repeat(np.arange(len(labels)), 10)
    copies = compute_metrics(labels.repeat(10), p.repeat(10), groups, resamples=300)
    single = compute_metrics(labels, p, resamples=300)
    assert copies["bootstrap"]["unit"] == "video" and copies["bootstrap"]["groups"] == len(labels)
    width = [np.diff(m["confidence_95"]["auc"])[0] for m in (copies, single)]
    assert width[0] == pytest.approx(width[1], rel=0.15)
    assert single["confidence_95"]["auc"][0] < single["auc"] < single["confidence_95"]["auc"][1]


def test_one_class_gives_null_not_a_number():
    result = compute_metrics(np.zeros(5, dtype=int), np.full(5, 0.2), resamples=5)
    assert result["auc"] is None and result["balanced_accuracy"] is None and result["accuracy"] == 1.0


def test_video_score_is_the_mean_of_frame_logits():
    logits = np.array([[0.0, 4.0], [0.0, -1.0], [3.0, 0.0]])
    labels, p = video_scores(logits, np.array([1, 1, 0]), np.array(["a", "a", "b"]))
    assert labels.tolist() == [1, 0]
    assert np.allclose(p, p_fake_from_logits(np.array([[0.0, 1.5], [3.0, 0.0]])))
    with pytest.raises(ValueError):
        video_scores(logits, np.array([1, 0, 0]), np.array(["a", "a", "b"]))


@pytest.mark.parametrize("frames, level", [(1, "image_level"), (2, "video_level")])
def test_report(tmp_path, tiny_factory, frames, level):
    rows = []
    for i in range(4):
        for f in range(frames):
            label = "fake" if i % 2 else "real"
            r = Row(f"toy/{i}_{f}.jpg", label, "drawn", f"v{i}", (), "test")
            save_crop(drawn_photo(i, bool(i % 2)).resize((320, 320)), tmp_path / r.path)
            rows.append(r)
    manifest, checkpoint = tmp_path / "manifests" / "toyset.csv", tmp_path / "m.pth"
    write_manifest(manifest, rows)
    save_checkpoint(checkpoint, TinyNet(), ARCH)
    report = evaluate(checkpoint, manifest, "standard", resamples=20)
    assert report["dataset"] == "toyset" and report["model"] == ARCH
    assert report["checkpoint_sha256"] == file_sha256(checkpoint) and len(report["git"]["commit"]) == 40
    assert report[level]["counts"] == {"real": 2, "fake": 2}
    assert report["temperature"] == 1.0 and "outcomes" not in report
    for sha, used in (("other", False), (file_sha256(checkpoint), True)):
        (tmp_path / "temperature.json").write_text(json.dumps({"temperature": 3.0, "checkpoint_sha256": sha}))
        (tmp_path / "thresholds.json").write_text(json.dumps({"real_below": 0.4, "fake_above": 0.6, "checkpoint_sha256": sha}))
        again = evaluate(checkpoint, manifest, "standard", resamples=5)
        assert (again["temperature"] == 3.0) is used and ("outcomes" in again) is used
    write_report(tmp_path / "r.json", report)
    assert json.loads((tmp_path / "r.json").read_text())["protocol"] == "standard"
