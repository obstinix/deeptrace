import pytest
import torch

from deepfake_recognition.architectures import IMAGE_SIZES, SUPPORTED_ARCHITECTURES
from deepfake_recognition.utils.model_factory import (
    build_model,
    get_gradcam_target_layer,
    supports_gradcam,
)


@pytest.mark.parametrize("architecture", SUPPORTED_ARCHITECTURES)
def test_every_model_gives_two_scores_per_picture(architecture):
    model = build_model(architecture).eval()
    size = IMAGE_SIZES[architecture]
    with torch.no_grad():
        assert model(torch.randn(2, 3, size, size)).shape == (2, 2)
    assert (get_gradcam_target_layer(model, architecture) is not None) == supports_gradcam(architecture)


def test_unknown_model_is_refused():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("nonexistent")
