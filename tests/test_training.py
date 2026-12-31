"""The training loop: repeatable augmentation, exact resuming, and safe settings."""
import copy
import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from deepfake_recognition.checkpoint import load_model
from deepfake_recognition.data.augment import DEFAULTS, augment, merged
from deepfake_recognition.data.manifest import CropLoader, ManifestDataset, Row, write_manifest
from deepfake_recognition.preprocess import save_crop, to_input, to_input_batch
from deepfake_recognition.training.trainer import (
    Trainer,
    draw_epoch,
    lr_factor,
    parameter_groups,
    update_ema,
)
from deepfake_recognition.utils import model_factory
from tests.conftest import ARCH, TinyNet, drawn_photo


class DropoutNet(TinyNet):
    """TinyNet with dropout, so a wrong random state after resuming changes the weights."""

    def forward(self, x):
        return self.classifier(nn.functional.dropout(self.features(x), 0.3, self.training))


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    rows = []
    for i in range(24):
        fake, split = i % 2 == 1, "val" if i >= 16 else "train"
        rows.append(Row(f"toy/{i:02d}.jpg", "fake" if fake else "real", "drawn", str(i), (), split))
        save_crop(drawn_photo(i, fake).crop((160, 160, 480, 480)), root / rows[-1].path)
    write_manifest(root / "manifests" / "toy.csv", rows)
    return root / "manifests" / "toy.csv"


@pytest.fixture
def config(manifest, monkeypatch):
    monkeypatch.setattr(model_factory, "build_model", lambda *args, **kwargs: DropoutNet())
    return {
        "model": {"architecture": ARCH},
        "data": {"manifest": str(manifest)},
        "training": {"epochs": 4, "batch_size": 8, "lr_backbone": 1e-3, "lr_backbone_first": 1e-3, "lr_head": 1e-3},
    }


def trainer(config, run_dir):
    return Trainer(copy.deepcopy(config), run_dir, device="cpu", threads=2)


def same_state(a, b):
    a, b = a.state_dict(), b.state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---------------------------------------------------------------- resuming

def test_a_killed_run_resumes_to_exactly_the_same_result(config, tmp_path, monkeypatch):
    whole = trainer(config, tmp_path / "whole")
    whole.fit()

    killed = trainer(config, tmp_path / "killed")
    step, last_step = killed.train_step, 2 * killed.steps_per_epoch + 1

    def die(images, targets):
        if killed.step == last_step:  # in the middle of epoch 3
            raise KeyboardInterrupt
        return step(images, targets)

    monkeypatch.setattr(killed, "train_step", die)
    with pytest.raises(KeyboardInterrupt):
        killed.fit()

    torch.manual_seed(12345)  # a new process starts with some other random state
    resumed = trainer(config, tmp_path / "killed")
    resumed.resume()
    assert (resumed.epoch, resumed.step) == (2, 2 * resumed.steps_per_epoch)
    resumed.fit()

    assert same_state(whole.model, resumed.model) and same_state(whole.ema, resumed.ema)
    old, new = whole.optimizer.state_dict()["state"], resumed.optimizer.state_dict()["state"]
    assert all(torch.equal(old[p]["exp_avg_sq"], new[p]["exp_avg_sq"]) for p in old)
    timing = ("seconds", "images_per_second", "max_temperature_c")
    histories = [[{k: v for k, v in h.items() if k not in timing} for h in t.history] for t in (whole, resumed)]
    assert histories[0] == histories[1] and len(histories[0]) == 4
    assert whole.best == resumed.best


def test_resume_refuses_changed_settings_or_data(config, tmp_path, manifest):
    trainer(config, tmp_path / "run").fit(stop_after=1)
    changed = copy.deepcopy(config)
    changed["training"]["lr_head"] = 5e-3
    with pytest.raises(ValueError, match="training changed"):
        trainer(changed, tmp_path / "run").resume()
    text = manifest.read_text().splitlines()
    other = manifest.with_name("other.csv")
    other.write_text("\n".join(text[:-1]) + "\n")
    changed = copy.deepcopy(config)
    changed["data"]["manifest"] = str(other)
    with pytest.raises(ValueError, match="manifest_sha256 changed"):
        trainer(changed, tmp_path / "run").resume()


# ------------------------------------------------- choosing the best epoch

def test_best_epoch_is_chosen_on_auc_and_patience_stops_the_run(config, tmp_path, monkeypatch):
    config["training"].update(epochs=20, patience=2)
    run = trainer(config, tmp_path / "run")
    aucs, accuracies = iter([0.7, 0.9, 0.8, 0.85, 0.99]), iter([0.6, 0.6, 0.95, 0.99, 0.99])
    monkeypatch.setattr(run, "validate", lambda: {"val_auc": next(aucs), "val_balanced_accuracy": next(accuracies)})
    weights = {}
    save = run.save
    monkeypatch.setattr(run, "save", lambda: (weights.update({run.epoch: copy.deepcopy(run.ema.state_dict())}), save()))
    run.fit()
    assert run.epoch == 4 and run.best == {"auc": 0.9, "epoch": 2}
    model, meta = load_model(tmp_path / "run" / "best.pth")
    assert meta["epoch"] == 2 and meta["dataset"] == "toy"
    assert all(torch.equal(v, weights[2][k]) for k, v in model.state_dict().items())
    record = json.loads((tmp_path / "run" / "history.json").read_text())
    assert record["dataset"] == "toy" and len(record["epochs"]) == 4


# ------------------------------------------------------------------ memory

def test_running_out_of_memory_splits_the_batch_and_keeps_the_gradient(config, tmp_path):
    class Limited(nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = nn.Linear(3, 2)

        def forward(self, x):
            if len(x) > self.limit:
                raise torch.cuda.OutOfMemoryError("test")
            return self.classifier(x.mean(dim=(2, 3)))

    images, targets = torch.randn(8, 3, 16, 16), torch.tensor([0, 1] * 4)
    gradients = []
    for limit, parts in ((8, 1), (3, 4)):
        run = trainer(config, tmp_path / "run")
        torch.manual_seed(0)
        run.model = Limited()
        run.model.limit = limit
        run.ema = copy.deepcopy(run.model)
        run.settings["clip_norm"] = 1e9
        run.optimizer = torch.optim.AdamW(parameter_groups(run.model, run.settings))
        run.train_step(images, targets)
        assert run.accumulate == parts
        gradients.append(run.model.classifier.weight.grad)
    assert torch.allclose(*gradients, atol=1e-6)
    run.model.limit = 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        run.train_step(images, targets)


# ---------------------------------------------------- schedule and settings

def test_schedule_is_continuous():
    total, warmup = 1000, 100
    curve = np.array([lr_factor(s, warmup, total) for s in range(total)])
    assert curve[0] < 0.02 and curve.argmax() == warmup and curve.max() == 1.0 and curve[-1] < 0.011
    assert np.abs(np.diff(curve)).max() < 0.011


def test_learning_rates_grow_with_depth_on_the_real_model():
    model = model_factory.build_model(ARCH)
    settings = {"lr_head": 1e-4, "lr_backbone": 5e-5, "lr_backbone_first": 2e-5, "weight_decay": 0.02}
    groups = parameter_groups(model, settings)
    lr = {n: g["lr"] for g in groups for n in g["names"]}
    decay = {n: g["weight_decay"] for g in groups for n in g["names"]}
    assert lr.keys() == {n for n, _ in model.named_parameters()}
    assert sum(len(g["params"]) for g in groups) == len(lr)
    order = [lr["conv_stem.weight"], *(next(v for n, v in lr.items() if n.startswith(f"blocks.{i}.")) for i in range(7)),
             lr["conv_head.weight"], lr["classifier.weight"]]
    assert order == sorted(order) and len(set(order)) == len(order)
    assert order[0] == pytest.approx(2e-5) and order[-2] == pytest.approx(5e-5) and order[-1] == 1e-4
    assert decay["classifier.bias"] == decay["bn1.weight"] == 0 and decay["conv_stem.weight"] == 0.02


@pytest.mark.parametrize("architecture", ["efficientnet_b0", "efficientnet_b3"])
def test_untrained_models_start_without_an_opinion(architecture):
    model = model_factory.build_model(architecture).eval()
    size = model_factory.IMAGE_SIZES[architecture]
    with torch.no_grad():
        logits = model(torch.randn(4, 3, size, size))
    assert (logits[:, 1] - logits[:, 0]).abs().max() < 1


def test_ema_averages_weights_and_buffers():
    model, average = nn.BatchNorm1d(1), nn.BatchNorm1d(1)
    with torch.no_grad():
        model.weight.fill_(3.0)
        model.running_mean.fill_(2.0)
        model.num_batches_tracked.fill_(7)
    update_ema(average, model, step=10**6, decay=0.75)
    assert average.weight.item() == pytest.approx(1.5) and average.running_mean.item() == pytest.approx(0.5)
    assert average.num_batches_tracked.item() == 7


def test_unknown_settings_are_errors(config, tmp_path):
    config["training"]["learning_rate"] = 1
    with pytest.raises(ValueError, match="learning_rate"):
        trainer(config, tmp_path)
    with pytest.raises(ValueError, match="jpeg.qualty"):
        merged({"jpeg": {"qualty": [1, 2]}})


# ---------------------------------------------------- sampling, augmentation

def test_epochs_are_repeatable_balanced_and_different():
    weights = np.array([1 / 900] * 900 + [1 / 100] * 100)
    first = draw_epoch(weights, 4000, seed=0, epoch=1)
    assert first == draw_epoch(weights, 4000, seed=0, epoch=1)
    assert first != draw_epoch(weights, 4000, seed=0, epoch=2) and first != draw_epoch(weights, 4000, seed=1, epoch=1)
    assert np.mean([i >= 900 for i in first]) == pytest.approx(0.5, abs=0.03)


def test_every_epoch_of_a_run_draws_its_own_images(config, tmp_path, monkeypatch):
    run, seen = trainer(config, tmp_path / "run"), {}
    batches = run.train_loader.batches
    monkeypatch.setattr(run.train_loader, "batches", lambda drawn, epoch: (seen.update({epoch: drawn}), batches(drawn, epoch))[1])
    run.fit(stop_after=2)
    assert list(seen) == [1, 2] and seen[1] != seen[2]


def test_loader_keeps_order_and_repeats_augmentation(manifest):
    dataset = ManifestDataset(manifest, "train", 224)
    indices = [3, 1, 2, 0, 5, 4, 7]
    runs = [list(CropLoader(dataset, 2, threads, augmentation=merged(None)).batches(indices, epoch=1)) for threads in (0, 3)]
    assert [len(t) for _, t in runs[0]] == [2, 2, 2, 1]
    assert torch.cat([t for _, t in runs[0]]).tolist() == [i % 2 for i in indices]
    assert all(torch.equal(a, b) and torch.equal(t, u) for (a, t), (b, u) in zip(*runs))
    other = next(CropLoader(dataset, 2, 0, augmentation=merged(None)).batches(indices, epoch=2))
    assert not torch.equal(other[0], runs[0][0][0])
    assert len(list(CropLoader(dataset, 2, 2, drop_last=True).batches(indices))) == 3


def test_loader_reports_a_broken_file_and_stops(manifest, monkeypatch):
    dataset = ManifestDataset(manifest, "train", 224)
    monkeypatch.setattr(dataset, "crop", lambda index: (_ for _ in ()).throw(OSError("broken")))
    with pytest.raises(OSError, match="broken"):
        list(CropLoader(dataset, 2, 2).batches(range(6)))


@pytest.mark.parametrize("size", [224, 300])
def test_batch_preprocessing_equals_the_shared_one(size):
    crops = np.stack([np.asarray(drawn_photo(i, bool(i % 2)).resize((320, 320))) for i in range(3)])
    batch = to_input_batch(torch.from_numpy(crops), size).numpy()
    assert np.abs(batch - np.stack([to_input(c, size) for c in crops])).max() < 5e-6


@pytest.mark.parametrize("name", list(DEFAULTS))
def test_every_augmentation_changes_the_picture_and_keeps_its_form(name):
    image = np.asarray(drawn_photo(0, True).resize((320, 320)))
    before = image.copy()
    settings = {k: {**v, "p": float(k == name)} for k, v in DEFAULTS.items()}
    out = augment(image, np.random.default_rng(1), settings)
    assert out.shape == image.shape and out.dtype == np.uint8 and not np.array_equal(out, image)
    assert np.array_equal(image, before)
    nothing = {k: {**v, "p": 0.0} for k, v in DEFAULTS.items()}
    assert np.array_equal(augment(image, np.random.default_rng(1), nothing), image)
