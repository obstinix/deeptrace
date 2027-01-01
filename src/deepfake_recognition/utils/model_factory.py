import timm
import torch.nn as nn

from deepfake_recognition.architectures import IMAGE_SIZES, SUPPORTED_ARCHITECTURES
from deepfake_recognition.models.efficientnet import DeepfakeEfficientNet

__all__ = ["IMAGE_SIZES", "SUPPORTED_ARCHITECTURES", "build_model", "count_parameters", "get_gradcam_target_layer", "supports_gradcam"]


def build_model(architecture: str, num_classes: int = 2, dropout: float = 0.5, pretrained: bool = False) -> nn.Module:
    arch = architecture.lower()
    if arch == "efficientnet_b0":
        model = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout)
        nn.init.normal_(model.classifier.weight, std=0.01)
        nn.init.zeros_(model.classifier.bias)
        return model
    if arch == "efficientnet_b3":
        return DeepfakeEfficientNet(pretrained=pretrained, dropout=dropout, freeze_backbone=False)
    if arch == "vit_b16":
        return timm.create_model("vit_base_patch16_224", pretrained=pretrained, num_classes=num_classes, drop_rate=dropout, attn_drop_rate=0.0)
    raise ValueError(f"Unknown architecture: '{architecture}'. Supported: {list(SUPPORTED_ARCHITECTURES)}")


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module | None:
    if not supports_gradcam(architecture):
        return None
    return getattr(model, "backbone", model).blocks[-1][-1]


def supports_gradcam(architecture: str) -> bool:
    """Return True if this architecture uses Grad-CAM for explainability.
    ViT uses AttentionRollout instead."""
    return "vit" not in architecture.lower()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
