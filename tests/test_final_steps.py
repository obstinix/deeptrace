"""The steps between training and publishing: 16-bit checkpoints, and an ensemble that is tested as it was judged."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from training import evaluate as evaluation
from training import fit_ensemble, train

from deepfake_recognition.checkpoint import file_sha256, load_model, save_checkpoint
from deepfake_recognition.data.manifest import Row, write_manifest
from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.preprocess import save_crop
from deepfake_recognition.utils.ensemble import EnsembleScorer
from tests.conftest import ARCH, TinyNet, drawn_photo

ORDER = ["efficientnet_b0", "efficientnet_b3", "vit_b16"]


@pytest.fixture
def votes():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 200)
    return labels, np.clip(0.3 + 0.4 * labels[:, None] + rng.normal(0, [0.1, 0.25, 0.3], (400, 3)), 0, 1)


@pytest.mark.parametrize("strategy", ["weighted_average", "learned"])
def test_many_pictures_score_like_one_and_survive_saving(tmp_path, votes, strategy):
    labels, x = votes
    path = str(tmp_path / "weights.json")
    scorer = EnsembleScorer(weights={"efficientnet_b0": 0.5, "efficientnet_b3": 0.3, "vit_b16": 0.2})
    if strategy == "learned":
        scorer.fit_learned(x, labels, ORDER, save=False)
    scorer.save(path)
    loaded, together = EnsembleScorer(weights_path=path), scorer.combine(x, ORDER)
    shuffled = [2, 0, 1]
    assert np.allclose(together, loaded.combine(x[:, shuffled], [ORDER[i] for i in shuffled]))
    one_by_one = [loaded.score(dict(zip(ORDER, map(float, row))))["ensemble_fake_prob"] for row in x[:50]]
    assert np.allclose(together[:50], one_by_one, atol=1e-4)


def test_out_of_fold_scores_do_not_know_the_answer(votes):
    labels, x = votes
    assert ((fit_ensemble.learned_out_of_fold(x, labels, ORDER) >= 0.5) == labels).mean() > 0.9
    random = np.random.default_rng(1).permutation(labels)
    assert abs(((fit_ensemble.learned_out_of_fold(x, random, ORDER) >= 0.5) == random).mean() - 0.5) < 0.1


@pytest.fixture
def toy(tmp_path, tiny_factory, monkeypatch):
    """A manifest with three kinds of pictures and three calibrated toy models."""
    rows = []
    for i in range(12):
        source = ("photos", "swap", "text2img")[i % 3]
        row = Row(f"toy/{i}.jpg", "real" if i % 3 == 0 else "fake", source, f"v{i}", (), "test")
        save_crop(drawn_photo(i, i % 3 > 0).resize((320, 320)), tmp_path / row.path)
        rows.append(row)
    manifest = tmp_path / "manifests" / "toyset.csv"
    write_manifest(manifest, rows)
    paths = {}
    for n, name in enumerate(ORDER):
        torch.manual_seed(n)
        paths[name] = tmp_path / name / "best.pth"
        save_checkpoint(paths[name], TinyNet(), name)
        (paths[name].parent / "temperature.json").write_text(json.dumps({"temperature": 1.5 + n, "checkpoint_sha256": file_sha256(paths[name])}))
    monkeypatch.setattr(evaluation, "SUPPORTED_ARCHITECTURES", {k: str(v) for k, v in paths.items()})
    weights = tmp_path / "weights.json"
    EnsembleScorer(weights=dict.fromkeys(ORDER, 1.0)).save(str(weights))
    weights.write_text(json.dumps({**json.loads(weights.read_text()), "checkpoints": {k: file_sha256(v) for k, v in paths.items()}}))
    return manifest, weights, paths


def test_the_ensemble_report(toy):
    manifest, weights, paths = toy
    report = evaluation.evaluate_ensemble(weights, manifest, "unseen", resamples=5)
    assert report["model"] == "ensemble" and report["image_level"]["counts"] == {"real": 4, "fake": 8}
    assert set(report["called_fake_by_source"]) == {"photos", "swap", "text2img"}
    json.dumps(report)
    # The same as averaging the calibrated scores by hand
    dataset = evaluation.ManifestDataset(manifest, "test", 224)
    by_hand = np.mean([p_fake_from_logits(evaluation.predict_logits(load_model(p)[0], dataset, "cpu") / (1.5 + n))
                       for n, p in enumerate(paths.values())], axis=0)
    share = (by_hand[[r.source == "swap" for r in dataset.rows]] >= 0.5).mean()
    assert report["called_fake_by_source"]["swap"]["called_fake"] == pytest.approx(share)


def test_the_ensemble_refuses_other_checkpoints(toy):
    manifest, weights, paths = toy
    torch.manual_seed(99)
    save_checkpoint(paths["vit_b16"], TinyNet(), "vit_b16")
    with pytest.raises(ValueError, match="not the checkpoint"):
        evaluation.evaluate_ensemble(weights, manifest, "unseen", resamples=5)


def test_publishing_in_16_bit(tmp_path, tiny_factory, monkeypatch):
    run = tmp_path / "run"
    save_checkpoint(run / "best.pth", TinyNet(), ARCH)
    (run / "history.json").write_text("{}")
    config = tmp_path / "config.yaml"
    config.write_text(f"model: {{architecture: {ARCH}}}\ndata: {{manifest: toy.csv}}\n")
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config), "--run-dir", str(run), "--publish", "--half"])
    train.main()
    published = Path(tmp_path, "checkpoints", ARCH, "best.pth")
    weights = torch.load(published, weights_only=True)["model_state_dict"]
    assert all(v.dtype == torch.float16 for v in weights.values() if v.is_floating_point())
    x = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        full, half = load_model(run / "best.pth")[0](x), load_model(published)[0](x)
    assert half.dtype == torch.float32 and torch.allclose(full, half, atol=1e-2)
