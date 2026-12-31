"""Write the results that the TypeScript preprocessing must reproduce.

    python tests/make_browser_fixtures.py

Run it again whenever preprocess.py, face_pipeline.py or preprocess.json changes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from deepfake_recognition.preprocess import align_matrix, to_input, warp  # noqa: E402
from deepfake_recognition.utils.face_pipeline import (  # noqa: E402
    FaceDetection,
    Keypoints,
    detection_windows,
    filter_by_size,
    nms,
)


def main() -> None:
    rng = np.random.default_rng(0)
    # A smooth picture with detail, small enough to store as numbers
    y, x = np.mgrid[0:90, 0:120]
    image = np.stack([127 + 90 * np.sin(x / 7 + c) * np.cos(y / (5 + c)) for c in range(3)], axis=-1)
    image = np.clip(image + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)
    warps = []
    for left, right, size in (((40, 40), (70, 42), 24), ((20.5, 60.25), (100, 30), 16), ((5, 10), (115, 12), 12), ((60, 50), (55, 80), 20)):
        matrix = align_matrix(left, right, size)
        warps.append({"eyes": [*left, *right], "size": size, "matrix": matrix.tolist(), "crop": warp(image, matrix, size).ravel().tolist()})
    crop = rng.integers(0, 256, (40, 40, 3), dtype=np.uint8)
    inputs = [{"size": s, "values": [round(float(v), 6) for v in to_input(crop, s).ravel()]} for s in (28, 40)]
    boxes = []
    for _ in range(60):
        cx, cy, w, conf = rng.uniform(-10, 650), rng.uniform(-10, 490), rng.uniform(20, 220), rng.uniform(0.5, 1)
        boxes.append([cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2, conf])
    clip = [FaceDetection(max(0, b[0]), max(0, b[1]), min(640, b[2]), min(480, b[3]), b[4], Keypoints()) for b in boxes]
    kept = nms(filter_by_size(clip, 640, 480, 0.0, 40))
    data = {
        "image": {"width": 120, "height": 90, "rgb": image.ravel().tolist()}, "warps": warps,
        "crop": crop.ravel().tolist(), "inputs": inputs,
        "windows": [{"width": w, "height": h, "windows": [list(v) for v in detection_windows(w, h)]}
                    for w, h in ((500, 400), (641, 480), (1283, 957), (3000, 1999), (900, 2401))],
        "boxes": boxes, "kept": [[f.x1, f.y1, f.x2, f.y2, f.confidence] for f in kept],
    }
    out = ROOT / "site" / "tests" / "fixtures" / "preprocess.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
