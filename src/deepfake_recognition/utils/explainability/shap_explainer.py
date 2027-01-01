from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from deepfake_recognition.labels import FAKE
from deepfake_recognition.preprocess import to_tensor

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False


class ShapExplainer:
    def __init__(
        self,
        n_background:   int           = 50,
        n_evals:        int           = 50,
        fake_class_idx: int           = FAKE,
        device:         torch.device | None = None,
    ):
        if not _SHAP_AVAILABLE:
            raise ImportError("shap is required: pip install shap")

        self.n_background   = n_background
        self.n_evals        = n_evals
        self.fake_class_idx = fake_class_idx
        self.device         = device or torch.device("cpu")

        self._background: list[Image.Image] = []

    def set_background(self, images: list[Image.Image]) -> None:
        self._background = [img.convert("RGB") for img in images[:self.n_background]]
        print(f"[shap] background set: {len(self._background)} images")

    def _get_or_build_background(
        self,
        query_tensor: torch.Tensor,
    ) -> torch.Tensor:
        if self._background:
            return torch.stack(
                [to_tensor(img, query_tensor.shape[-1]) for img in self._background]
            ).to(query_tensor.device)

        bg = torch.randn(
            self.n_background,
            *query_tensor.shape[1:],
            device=query_tensor.device,
        ) * 0.1
        return bg

    def explain(
        self,
        image:  Image.Image,
        model:  nn.Module,
        device: torch.device | None = None,
        image_size: int = 224,
    ) -> tuple[Image.Image, dict]:
        t0  = time.perf_counter()
        dev = device or self.device

        model.eval()

        query_tensor = to_tensor(image, image_size).unsqueeze(0).to(dev)
        background   = self._get_or_build_background(query_tensor)

        explainer = shap.GradientExplainer(
            model,
            background,
        )

        shap_values = explainer.shap_values(
            query_tensor,
            nsamples=self.n_evals,
        )

        sv = shap_values[self.fake_class_idx]
        if sv.ndim == 4:
            sv = sv[0]
        sv = sv.transpose(1, 2, 0)

        sv_magnitude = np.abs(sv).mean(axis=-1)

        sv_signed = sv.sum(axis=-1)

        overlay = self._render_overlay(image, sv_magnitude, sv_signed)

        elapsed_ms = (time.perf_counter() - t0) * 1000

        metadata = {
            "method":             "shap",
            "n_background":       int(background.shape[0]),
            "n_evals":            self.n_evals,
            "fake_class_idx":     self.fake_class_idx,
            "max_shap_magnitude": round(float(sv_magnitude.max()), 6),
            "mean_shap_magnitude": round(float(sv_magnitude.mean()), 6),
            "positive_pixels":    int((sv_signed > 0).sum()),
            "negative_pixels":    int((sv_signed < 0).sum()),
            "inference_time_ms":  round(elapsed_ms, 1),
        }

        return overlay, metadata

    @staticmethod
    def _render_overlay(
        original:     Image.Image,
        magnitude:    np.ndarray,
        signed:       np.ndarray,
        alpha:        float = 0.55,
    ) -> Image.Image:
        mag_max = magnitude.max()
        if mag_max > 0:
            magnitude = magnitude / mag_max

        heatmap = np.zeros((224, 224, 3), dtype=np.float32)
        pos_mask = signed > 0
        neg_mask = signed < 0

        heatmap[:, :, 0] = np.where(pos_mask, magnitude, 0)
        heatmap[:, :, 2] = np.where(neg_mask, magnitude, 0)

        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        heatmap_img   = Image.fromarray(heatmap_uint8).resize(
            original.size, Image.BILINEAR
        )

        orig_rgb = original.convert("RGB")
        blended  = Image.blend(orig_rgb, heatmap_img, alpha=alpha)
        return blended
