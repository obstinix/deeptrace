"""Score faces with one trained checkpoint."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from deepfake_recognition.checkpoint import load_model
from deepfake_recognition.data.transforms import get_tta_transforms
from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.preprocess import load_image, to_tensor
from deepfake_recognition.utils.face_pipeline import FacePipeline
from deepfake_recognition.utils.gradcam import generate_gradcam_base64

NO_FACE = {"label": "no_face", "confidence": None, "prob_real": None, "prob_fake": None}


class Predictor:
    """Finds the largest face and scores it. Reports label "no_face" if there is none."""

    def __init__(self, model: torch.nn.Module, device: str, img_size: int = 224):
        self.model = model.to(device).eval()
        self.device = device
        self.img_size = img_size
        self.faces = FacePipeline()

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str | Path, device: str = "auto") -> Predictor:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else \
                     "mps" if torch.backends.mps.is_available() else "cpu"
        model, meta = load_model(checkpoint_path, device)
        return cls(model, device, meta["preprocess"]["input_size"])

    def crop_largest_face(self, image: Image.Image) -> Image.Image | None:
        found = self.faces.detect(image)
        return self.faces.crop(image, max(found, key=lambda f: f.area)) if found else None

    @torch.no_grad()
    def crop_logits(self, crop: Image.Image, use_tta: bool = False) -> np.ndarray:
        """Logits for one aligned crop, averaged over the fixed views if use_tta is set."""
        views = [view(crop) for view in get_tta_transforms(self.img_size)] if use_tta \
            else [to_tensor(crop, self.img_size)]
        return self.model(torch.stack(views).to(self.device)).float().mean(0).cpu().numpy()

    def predict_crop(self, crop: Image.Image, use_tta: bool = False) -> float:
        """p_fake for one aligned crop."""
        return float(p_fake_from_logits(self.crop_logits(crop, use_tta)))

    def predict_pil(self, img: Image.Image, use_tta: bool = False) -> dict:
        image = load_image(img)
        crop = self.crop_largest_face(image)
        if crop is None:
            return {**NO_FACE, "gradcam_image": None}
        score = self.predict_crop(crop, use_tta)
        heatmap = None
        try:
            tensor = to_tensor(crop, self.img_size).unsqueeze(0).to(self.device).requires_grad_(True)
            heatmap = generate_gradcam_base64(self.model, tensor, crop)
        except Exception as e:
            print(f"WARNING: Grad-CAM failed: {e}")
        return {**_verdict(score), "gradcam_image": heatmap}

    def predict_video(self, video_path: str, n_frames: int = 16) -> dict:
        """Average the logits of the largest face in evenly spaced frames."""
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        logits, frames = [], []
        for i in range(n_frames):
            index = int(i * total / n_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            crop = self.crop_largest_face(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if crop is None:
                continue
            logits.append(self.crop_logits(crop))
            score = float(p_fake_from_logits(logits[-1]))
            frames.append({"frame_idx": index, "label": _verdict(score)["label"], "prob_fake": round(score, 4)})
        cap.release()
        if not logits:
            return {**NO_FACE, "frames_analyzed": 0, "frame_predictions": []}
        score = float(p_fake_from_logits(np.mean(logits, axis=0)))
        return {**_verdict(score), "frames_analyzed": len(frames), "frame_predictions": frames}


def _verdict(score: float) -> dict:
    return {"label": "fake" if score >= 0.5 else "real", "confidence": max(score, 1 - score),
            "prob_real": 1 - score, "prob_fake": score}
