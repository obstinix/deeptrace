"""Face detection and aligned crops.

Uses the MediaPipe Tasks face detector with the same model file as the browser.
All settings come from preprocess.json; the geometry lives in preprocess.py.

    photo -> detect() -> list[FaceDetection] -> crop() -> 320 x 320 aligned face

If no face is found the lists are empty. Callers must report that, and must not
score the whole photo instead.
"""
from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from deepfake_recognition.preprocess import CROP_SIZE, PARAMS, align_matrix, outside_fraction, warp

_DETECTOR = PARAMS["detector"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Keypoints:
    """Facial landmarks returned by MediaPipe, in pixels."""
    right_eye:     Tuple[float, float] = (0.0, 0.0)
    left_eye:      Tuple[float, float] = (0.0, 0.0)
    nose_tip:      Tuple[float, float] = (0.0, 0.0)
    mouth_right:   Tuple[float, float] = (0.0, 0.0)
    mouth_left:    Tuple[float, float] = (0.0, 0.0)


@dataclass
class FaceDetection:
    """
    All data about a single detected face.
    Coordinates are in absolute pixels of the source image.
    """
    # Bounding box
    x1: float
    y1: float
    x2: float
    y2: float

    # Detection confidence
    confidence: float

    # 5-point landmarks in absolute pixel coords
    keypoints: Keypoints = field(default_factory=Keypoints)

    # Face index (0-based) in multi-face images
    face_idx: int = 0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "face_idx":   self.face_idx,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x1": round(self.x1),
                "y1": round(self.y1),
                "x2": round(self.x2),
                "y2": round(self.y2),
                "width":  round(self.width),
                "height": round(self.height),
            },
            "keypoints": {
                "right_eye":   [round(self.keypoints.right_eye[0]),
                                round(self.keypoints.right_eye[1])],
                "left_eye":    [round(self.keypoints.left_eye[0]),
                                round(self.keypoints.left_eye[1])],
                "nose_tip":    [round(self.keypoints.nose_tip[0]),
                                round(self.keypoints.nose_tip[1])],
                "mouth_right": [round(self.keypoints.mouth_right[0]),
                                round(self.keypoints.mouth_right[1])],
                "mouth_left":  [round(self.keypoints.mouth_left[0]),
                                round(self.keypoints.mouth_left[1])],
            },
        }


# ---------------------------------------------------------------------------
# NMS and size filtering
# ---------------------------------------------------------------------------

def nms(
    detections: List["FaceDetection"],
    iou_threshold: float = 0.45,
) -> List["FaceDetection"]:
    """
    Non-Maximum Suppression — remove duplicate / heavily-overlapping detections.
    Keeps the highest-confidence box when two boxes overlap above iou_threshold.

    Args:
        detections:    List of FaceDetection, sorted by confidence descending.
        iou_threshold: Boxes with IoU above this are considered duplicates.

    Returns:
        Filtered list, still sorted by confidence descending.
    """
    if len(detections) <= 1:
        return detections

    # Sort by confidence descending
    dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    keep = []

    while dets:
        best = dets.pop(0)
        keep.append(best)
        remaining = []
        for d in dets:
            if _iou(best, d) < iou_threshold and _overlap(best, d) < _DETECTOR["nms_contained"]:
                remaining.append(d)
        dets = remaining

    # Re-index
    for i, f in enumerate(keep):
        f.face_idx = i

    return keep


def _overlap(a: "FaceDetection", b: "FaceDetection") -> float:
    """Shared area as a share of the smaller box. High when one box is inside the other."""
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / (min(a.area, b.area) + 1e-6)


def _iou(a: "FaceDetection", b: "FaceDetection") -> float:
    """Intersection-over-Union for two FaceDetection bounding boxes."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter   = inter_w * inter_h

    if inter == 0.0:
        return 0.0

    union = a.area + b.area - inter
    return inter / (union + 1e-6)


def filter_by_size(
    detections: List["FaceDetection"],
    image_width: int,
    image_height: int,
    min_face_fraction: float = 0.03,
    min_face_pixels: int = 40,
) -> List["FaceDetection"]:
    """
    Remove faces that are too small to carry meaningful deepfake artefacts.

    A face is kept if BOTH conditions hold:
      - Its shorter side >= min_face_pixels (absolute)
      - Its area >= min_face_fraction * image area (relative)

    Args:
        min_face_fraction: Minimum ratio of face area to image area.
                           0.03 = face must be at least 3% of the image.
        min_face_pixels:   Minimum side length in pixels (absolute).
    """
    image_area = image_width * image_height
    kept = []
    for det in detections:
        short_side = min(det.width, det.height)
        face_frac  = det.area / (image_area + 1e-6)
        if short_side >= min_face_pixels and face_frac >= min_face_fraction:
            kept.append(det)
    # Re-index
    for i, f in enumerate(kept):
        f.face_idx = i
    return kept


# ---------------------------------------------------------------------------
# FacePipeline
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _model_bytes() -> bytes:
    path = Path(__file__).resolve().parents[1] / "assets" / _DETECTOR["model"]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _DETECTOR["sha256"]:
        raise RuntimeError(f"{path} does not match the SHA-256 in preprocess.json")
    return data


def _starts(length: int, tile: int, overlap: float) -> List[int]:
    """Evenly spaced tile positions that cover the whole length."""
    if tile >= length:
        return [0]
    count = math.ceil((length - tile) / (tile * (1 - overlap))) + 1
    return [round(i * (length - tile) / (count - 1)) for i in range(count)]


def detection_windows(width: int, height: int) -> List[Tuple[int, int, int, int]]:
    """Regions (x1, y1, x2, y2) to search: the whole photo, then tiles if it is large.

    The detector shrinks its input to 128 px, so on its own it misses faces narrower
    than about a tenth of the photo.
    """
    windows = [(0, 0, width, height)]
    for fraction in _DETECTOR["tile_fractions"]:
        tile = round(max(width, height) * fraction)
        if tile < _DETECTOR["min_tile_px"]:
            continue
        for y in _starts(height, tile, _DETECTOR["tile_overlap"]):
            for x in _starts(width, tile, _DETECTOR["tile_overlap"]):
                windows.append((x, y, min(x + tile, width), min(y + tile, height)))
    return windows


class FacePipeline:
    """Finds and crops faces. Create one per process and reuse it; it is thread-safe.

    The arguments only filter detections. How a face is cropped is fixed.
    """

    def __init__(
        self,
        min_detection_confidence: float = _DETECTOR["min_confidence"],
        max_faces: Optional[int] = None,
        iou_threshold: float = _DETECTOR["nms_iou"],
        min_face_fraction: float = 0.0,
        min_face_pixels: int = _DETECTOR["min_face_px"],
    ):
        self.min_detection_confidence = min_detection_confidence
        self.max_faces                = max_faces
        self.iou_threshold            = iou_threshold
        self.min_face_fraction        = min_face_fraction
        self.min_face_pixels          = min_face_pixels
        self.output_size              = CROP_SIZE
        self._detector: Optional[object] = None
        self._lock = threading.Lock()

    def _get_detector(self):
        if self._detector is None:
            from mediapipe.tasks.python import BaseOptions, vision
            self._detector = vision.FaceDetector.create_from_options(
                vision.FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_buffer=_model_bytes()),
                    min_detection_confidence=self.min_detection_confidence,
                )
            )
        return self._detector

    def close(self):
        with self._lock:
            if self._detector is not None:
                self._detector.close()
                self._detector = None

    # ---------------------------------------------------------------- detect

    def _detect_window(self, pixels: np.ndarray, window: Tuple[int, int, int, int]) -> List[FaceDetection]:
        import mediapipe as mp

        height, width = pixels.shape[:2]
        x1, y1, x2, y2 = window
        view = np.ascontiguousarray(pixels[y1:y2, x1:x2])
        found = self._get_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=view))
        margin = _DETECTOR["tile_edge_margin"] * max(x2 - x1, y2 - y1)
        is_tile = window != (0, 0, width, height)
        faces = []
        for det in found.detections:
            # Searching many tiles gives many chances for a false face, so ask for more certainty.
            if is_tile and det.categories[0].score < _DETECTOR["tile_min_confidence"]:
                continue
            box = det.bounding_box
            left, top = x1 + box.origin_x, y1 + box.origin_y
            right, bottom = left + box.width, top + box.height
            # A face cut off by a tile is found whole in the next tile.
            if (
                (x1 > 0 and left < x1 + margin) or (x2 < width and right > x2 - margin)
                or (y1 > 0 and top < y1 + margin) or (y2 < height and bottom > y2 - margin)
            ):
                continue
            points = [(x1 + k.x * (x2 - x1), y1 + k.y * (y2 - y1)) for k in det.keypoints]
            faces.append(FaceDetection(
                x1=max(0.0, float(left)), y1=max(0.0, float(top)),
                x2=min(float(width), float(right)), y2=min(float(height), float(bottom)),
                confidence=float(det.categories[0].score),
                # MediaPipe gives one mouth point; both mouth fields hold it.
                keypoints=Keypoints(
                    right_eye=points[0], left_eye=points[1], nose_tip=points[2],
                    mouth_right=points[3], mouth_left=points[3],
                ),
            ))
        return faces

    def detect(self, image: Image.Image) -> List[FaceDetection]:
        """All faces in an RGB photo, most confident first. Empty if there are none."""
        pixels = np.asarray(image.convert("RGB"))
        height, width = pixels.shape[:2]
        faces: List[FaceDetection] = []
        with self._lock:
            for window in detection_windows(width, height):
                faces.extend(self._detect_window(pixels, window))
        faces = filter_by_size(
            faces, image_width=width, image_height=height,
            min_face_fraction=self.min_face_fraction, min_face_pixels=self.min_face_pixels,
        )
        faces = nms(faces, iou_threshold=self.iou_threshold)
        if self.max_faces is not None:
            faces = faces[:self.max_faces]
        for i, face in enumerate(faces):
            face.face_idx = i
        return faces

    # ------------------------------------------------------------------ crop

    @staticmethod
    def matrix(face: FaceDetection) -> np.ndarray:
        return align_matrix(face.keypoints.right_eye, face.keypoints.left_eye)

    def crop(self, image: Image.Image, face: FaceDetection) -> Image.Image:
        """The aligned crop of one face."""
        return Image.fromarray(warp(np.asarray(image.convert("RGB")), self.matrix(face)))

    def outside_fraction(self, image: Image.Image, face: FaceDetection) -> float:
        return outside_fraction(self.matrix(face), image.width, image.height)

    # --------------------------------------------------------------- process

    def process(
        self,
        image: Image.Image,
    ) -> Tuple[List[FaceDetection], List[Image.Image]]:
        """
        Full pipeline: detect all faces, crop and align each one.

        Returns:
            (detections, crops)
            detections: list of FaceDetection (may be empty)
            crops:      parallel list of aligned face crops
                        Empty if no faces found.
        """
        detections = self.detect(image)
        crops      = [self.crop(image, det) for det in detections]
        return detections, crops

    # ----------------------------------------------------------- draw_boxes

    @staticmethod
    def draw_boxes(
        image: Image.Image,
        detections: List["FaceDetection"],
        verdicts: Optional[dict] = None,      # {face_idx: "fake"|"real"}
        color_fake: Tuple[int,int,int] = (255, 77, 77),    # red
        color_real: Tuple[int,int,int] = (0, 212, 160),    # teal
        color_unknown: Tuple[int,int,int] = (0, 212, 255), # cyan (default)
        thickness: int = 2,
        draw_keypoints: bool = True,
    ) -> Image.Image:
        """
        Draw bounding boxes (and optionally keypoints) on a PIL image.
        Returns a new PIL image — does not modify the original.

        If verdicts is provided, boxes are coloured by prediction:
          fake → red, real → teal, unknown → cyan.
        """
        img_np = np.array(image.convert("RGB"))

        for det in detections:
            if verdicts and det.face_idx in verdicts:
                color = color_fake if verdicts[det.face_idx] == "fake" else color_real
            else:
                color = color_unknown

            cv2.rectangle(
                img_np,
                (int(det.x1), int(det.y1)),
                (int(det.x2), int(det.y2)),
                color, thickness,
            )

            label = f"#{det.face_idx}"
            if verdicts and det.face_idx in verdicts:
                v = verdicts[det.face_idx]
                label += f" {v.upper()}"

            cv2.putText(
                img_np,
                label,
                (int(det.x1), max(0, int(det.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
            if draw_keypoints:
                for kp_name in ("right_eye", "left_eye", "nose_tip",
                                "mouth_right", "mouth_left"):
                    pt = getattr(det.keypoints, kp_name)
                    cv2.circle(img_np, (int(pt[0]), int(pt[1])), 3, color, -1)

        return Image.fromarray(img_np)
