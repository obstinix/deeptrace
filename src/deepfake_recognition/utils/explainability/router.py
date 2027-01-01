from __future__ import annotations

import base64
import io

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from deepfake_recognition.preprocess import to_tensor
from deepfake_recognition.utils.model_factory import (
    get_gradcam_target_layer,
    supports_gradcam,
)

ExplainMethod = str

FAST_METHODS = {"grad_cam", "attention_rollout", "auto"}
SLOW_METHODS = {"lime", "shap"}
ALL_METHODS  = FAST_METHODS | SLOW_METHODS


def _encode(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_numpy_model_fn(
    model:  nn.Module,
    device: torch.device,
    image_size: int,
):
    def fn(images: np.ndarray) -> np.ndarray:
        model.eval()
        batch = torch.stack([to_tensor(image, image_size) for image in images]).to(device)
        with torch.no_grad():
            logits = model(batch)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    return fn


def _run_gradcam(
    model:        nn.Module,
    arch:         str,
    input_tensor: torch.Tensor,
    original:     Image.Image,
) -> tuple[Image.Image, dict]:
    from deepfake_recognition.utils.gradcam import GradCAM
    target_layer = get_gradcam_target_layer(model, arch)
    cam          = GradCAM(model, target_layer=target_layer)

    try:
        heatmap = cam.generate(input_tensor)
    finally:
        cam.remove()

    import matplotlib
    cmap    = matplotlib.colormaps["jet"]
    colored = (cmap(heatmap)[:, :, :3] * 255).astype(np.uint8)
    heat_img = Image.fromarray(colored).resize(original.size, Image.BILINEAR)
    overlay  = Image.blend(original.convert("RGB"), heat_img, alpha=0.5)

    meta = {
        "method": "grad_cam",
        "architecture": arch,
        "heatmap_min": round(float(heatmap.min()), 4),
        "heatmap_max": round(float(heatmap.max()), 4),
    }
    return overlay, meta


def _run_attention_rollout(
    model:        nn.Module,
    input_tensor: torch.Tensor,
    original:     Image.Image,
) -> tuple[Image.Image, dict]:
    from deepfake_recognition.utils.attention_rollout import AttentionRollout
    rollout = AttentionRollout(model, head_fusion="mean", discard_ratio=0.9)
    mask    = rollout(input_tensor)
    overlay = AttentionRollout.overlay(original, mask, alpha=0.5, colormap="viridis")
    meta    = {
        "method": "attention_rollout",
        "mask_min": round(float(mask.min()), 4),
        "mask_max": round(float(mask.max()), 4),
    }
    return overlay, meta


def get_explanation(
    model:        nn.Module,
    arch:         str,
    input_tensor: torch.Tensor,
    original:     Image.Image,
    method:       ExplainMethod = "auto",
    device:       torch.device | None = None,
    lime_num_samples:     int  = 1000,
    lime_num_superpixels: int  = 75,
    lime_top_k:           int  = 10,
    lime_positive_only:   bool = False,
    shap_n_background:    int  = 50,
    shap_n_evals:         int  = 50,
    shap_explainer_instance = None,
) -> tuple[str | None, dict]:
    dev = device or next(model.parameters()).device

    if method == "auto":
        method = "grad_cam" if supports_gradcam(arch) else "attention_rollout"

    if method == "grad_cam" and not supports_gradcam(arch):
        raise ValueError(
            f"grad_cam is not supported for '{arch}'. "
            f"Use 'attention_rollout', 'lime', or 'shap' instead."
        )
    if method == "attention_rollout" and supports_gradcam(arch):
        raise ValueError(
            f"attention_rollout is only supported for ViT. "
            f"Use 'grad_cam', 'lime', or 'shap' for '{arch}'."
        )

    if method == "grad_cam":
        overlay, meta = _run_gradcam(model, arch, input_tensor, original)
        return _encode(overlay), meta

    if method == "attention_rollout":
        overlay, meta = _run_attention_rollout(model, input_tensor, original)
        return _encode(overlay), meta

    if method == "lime":
        from deepfake_recognition.utils.explainability.lime_explainer import LimeExplainer
        explainer = LimeExplainer(
            num_samples=lime_num_samples,
            num_superpixels=lime_num_superpixels,
            top_k_features=lime_top_k,
            positive_only=lime_positive_only,
        )
        model_fn = _build_numpy_model_fn(model, dev, input_tensor.shape[-1])
        overlay, meta = explainer.explain(original, model_fn)
        return _encode(overlay), meta

    if method == "shap":
        from deepfake_recognition.utils.explainability.shap_explainer import ShapExplainer
        if shap_explainer_instance is not None:
            explainer = shap_explainer_instance
        else:
            explainer = ShapExplainer(
                n_background=shap_n_background,
                n_evals=shap_n_evals,
                device=dev,
            )
        overlay, meta = explainer.explain(original, model, device=dev, image_size=input_tensor.shape[-1])
        return _encode(overlay), meta

    raise ValueError(f"Unknown explainability method: '{method}'. "
                     f"Valid: {sorted(ALL_METHODS)}")
