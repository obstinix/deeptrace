from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from deepfake_recognition.labels import FAKE

try:
    from lime import lime_image
    from lime.wrappers.scikit_image import SegmentationAlgorithm
    _LIME_AVAILABLE = True
except ImportError:
    _LIME_AVAILABLE = False

try:
    from skimage.segmentation import mark_boundaries
    _SKIMAGE_AVAILABLE = True
except ImportError:
    _SKIMAGE_AVAILABLE = False


class LimeExplainer:
    def __init__(
        self,
        num_samples:     int  = 1000,
        num_superpixels: int  = 75,
        top_k_features:  int  = 10,
        hide_rest:       bool = True,
        positive_only:   bool = False,
        batch_size:      int  = 32,
    ):
        if not _LIME_AVAILABLE:
            raise ImportError(
                "lime is required: pip install lime"
            )
        if not _SKIMAGE_AVAILABLE:
            raise ImportError(
                "scikit-image is required: pip install scikit-image"
            )

        self.num_samples     = num_samples
        self.num_superpixels = num_superpixels
        self.top_k_features  = top_k_features
        self.hide_rest       = hide_rest
        self.positive_only   = positive_only
        self.batch_size      = batch_size

        self._explainer = lime_image.LimeImageExplainer(verbose=False)

    def _build_predict_fn(
        self,
        model_fn: Callable[[np.ndarray], np.ndarray],
    ) -> Callable[[np.ndarray], np.ndarray]:
        batch_size = self.batch_size

        def predict_fn(images: np.ndarray) -> np.ndarray:
            all_probs = []
            for start in range(0, len(images), batch_size):
                batch = images[start : start + batch_size]
                probs = model_fn(batch)
                all_probs.append(probs)
            return np.vstack(all_probs)

        return predict_fn

    def explain(
        self,
        image:      Image.Image,
        model_fn:   Callable[[np.ndarray], np.ndarray],
        fake_class_idx: int = FAKE,
    ) -> tuple[Image.Image, dict]:
        t0 = time.perf_counter()

        img_rgb = np.array(image.convert("RGB"))

        predict_fn = self._build_predict_fn(model_fn)

        segmenter = SegmentationAlgorithm(
            "slic",
            n_segments=self.num_superpixels,
            compactness=10,
            sigma=1,
        )

        explanation = self._explainer.explain_instance(
            img_rgb,
            classifier_fn=predict_fn,
            top_labels=2,
            hide_color=0,
            num_samples=self.num_samples,
            segmentation_fn=segmenter,
            batch_size=self.batch_size,
        )

        temp_img, mask = explanation.get_image_and_mask(
            label=fake_class_idx,
            positive_only=self.positive_only,
            num_features=self.top_k_features,
            hide_rest=self.hide_rest,
        )

        if _SKIMAGE_AVAILABLE:
            bounded = mark_boundaries(
                temp_img.astype(np.uint8),
                explanation.segments,
                color=(0, 0.83, 1.0),
                mode="outer",
            )
            overlay = Image.fromarray((bounded * 255).astype(np.uint8))
        else:
            overlay = Image.fromarray(temp_img.astype(np.uint8))

        local_exp      = explanation.local_exp.get(fake_class_idx, [])
        top_features   = [
            {"superpixel_id": int(sp_id), "weight": round(float(w), 5)}
            for sp_id, w in sorted(local_exp, key=lambda x: abs(x[1]), reverse=True)
            [:self.top_k_features]
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        metadata   = {
            "method":           "lime",
            "num_samples":      self.num_samples,
            "num_superpixels":  int(explanation.segments.max()) + 1,
            "top_k_features":   self.top_k_features,
            "positive_only":    self.positive_only,
            "top_features":     top_features,
            "inference_time_ms": round(elapsed_ms, 1),
        }

        return overlay, metadata
