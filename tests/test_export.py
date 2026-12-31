"""The exported graph gives the same score as PyTorch, and its heatmap adds up to the score."""
import numpy as np
import pytest
import torch
from training.export_onnx import export_fp32, make_fp16, session

from deepfake_recognition.labels import FAKE, REAL
from deepfake_recognition.utils import model_factory


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = model_factory.build_model("efficientnet_b0").eval()
    path = tmp_path_factory.mktemp("onnx") / "b0.onnx"
    export_fp32(model, path, 224)
    return model, path


def test_scores_match_and_the_heatmap_adds_up(exported):
    model, path = exported
    x = torch.randn(3, 3, 224, 224)
    logits, cam, embedding = session(path).run(None, {"input": x.numpy()})
    with torch.no_grad():
        expected = model(x).numpy()
    assert np.allclose(logits, expected, atol=1e-4)
    assert cam.shape == (3, 7, 7) and embedding.shape == (3, 1280)
    bias = (model.classifier.bias[FAKE] - model.classifier.bias[REAL]).item()
    assert np.allclose(cam.mean(axis=(1, 2)) + bias, logits[:, FAKE] - logits[:, REAL], atol=1e-4)


def test_half_precision_keeps_the_interface(exported, tmp_path):
    model, path = exported
    make_fp16(path, tmp_path / "fp16.onnx")
    x = torch.randn(2, 3, 224, 224)
    logits = session(tmp_path / "fp16.onnx").run(["logits"], {"input": x.numpy()})[0]
    with torch.no_grad():
        assert np.allclose(logits, model(x).numpy(), atol=1e-2)
    assert (tmp_path / "fp16.onnx").stat().st_size < 0.6 * path.stat().st_size
