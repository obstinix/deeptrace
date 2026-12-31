"""One label order everywhere, and no checkpoint loads unless it can be trusted."""
import numpy as np
import pytest
import torch

from deepfake_recognition.checkpoint import CheckpointError, load_model, save_checkpoint
from deepfake_recognition.labels import FAKE, LABEL_MAP, REAL, p_fake, p_fake_from_logits
from tests.conftest import ARCH, TinyNet


def test_convention():
    assert (REAL, FAKE) == (0, 1)
    logits = torch.tensor([[2.0, -1.0], [-1.0, 2.0]])
    from_torch = p_fake(torch.softmax(logits, dim=1))
    assert from_torch[0] < 0.5 < from_torch[1]
    assert np.allclose(from_torch, p_fake_from_logits(logits.numpy()), atol=1e-6)


def test_p_fake_rejects_other_shapes():
    with pytest.raises(ValueError):
        p_fake(np.array([0.1, 0.2, 0.7]))


def test_round_trip(tmp_path, tiny_factory):
    model = TinyNet().eval()
    save_checkpoint(tmp_path / "m.pth", model, ARCH, epoch=3)
    loaded, meta = load_model(tmp_path / "m.pth", architecture=ARCH)
    x = torch.randn(2, 3, 224, 224)
    assert torch.equal(model(x), loaded(x))
    assert meta["label_map"] == LABEL_MAP and meta["preprocess"]["input_size"] == 224 and meta["epoch"] == 3
    assert not loaded.training
    assert [p.name for p in tmp_path.iterdir()] == ["m.pth"]


def _edit(tmp_path, change):
    path = tmp_path / "m.pth"
    save_checkpoint(path, TinyNet(), ARCH)
    data = torch.load(path, weights_only=True)
    change(data)
    torch.save(data, path)
    return path


@pytest.mark.parametrize("change, message", [
    (lambda d: d["model_state_dict"].pop("classifier.weight"), "classifier.weight"),
    (lambda d: d["model_state_dict"].update(extra=torch.zeros(1)), "extra"),
    (lambda d: d.pop("label_map"), "has no label_map"),
    (lambda d: d.pop("preprocess"), "has no preprocess"),
    (lambda d: d.update(label_map={"fake": 0, "real": 1}), "uses labels"),
    (lambda d: d["preprocess"].update(version=0), "different preprocessing"),
    (lambda d: d.update(architecture="vit_b16"), "holds a vit_b16 model"),
])
def test_refuses_untrustworthy_checkpoints(tmp_path, tiny_factory, change, message):
    with pytest.raises(CheckpointError, match=message):
        load_model(_edit(tmp_path, change), architecture=ARCH)


def test_refuses_missing_files_and_lfs_pointers(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_model(tmp_path / "none.pth")
    pointer = tmp_path / "pointer.pth"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(CheckpointError, match="git lfs pull"):
        load_model(pointer)
