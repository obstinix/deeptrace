"""Real intermediate results of the shipped model, for the "How it works" page.

    python scripts/make_pipeline_figures.py --checkpoint checkpoints/efficientnet_b0/best.pth

The picture is the drawn face from the test fixtures, so nobody has to be asked for permission.
Writes site/public/how/*.png and site/src/data/pipeline.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfake_recognition.checkpoint import file_sha256, load_model  # noqa: E402
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits  # noqa: E402
from deepfake_recognition.preprocess import PARAMS, load_image, to_tensor  # noqa: E402
from deepfake_recognition.utils.face_pipeline import FacePipeline  # noqa: E402

OUT = ROOT / "site" / "public" / "how"


def grid(maps: np.ndarray, columns: int, cell: int) -> Image.Image:
    """The channels that react most, as grey tiles."""
    order = np.argsort(-maps.std(axis=(1, 2)))[: columns * 2]
    sheet = np.full((2 * cell + 6, columns * (cell + 6) - 6), 255, dtype=np.uint8)
    for n, channel in enumerate(order):
        m = maps[channel]
        tile = ((m - m.min()) / (np.ptp(m) + 1e-9) * 235 + 10).astype(np.uint8)
        y, x = n // columns * (cell + 6), n % columns * (cell + 6)
        sheet[y:y + cell, x:x + cell] = cv2.resize(tile, (cell, cell), interpolation=cv2.INTER_NEAREST)
    return Image.fromarray(sheet)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    photo = load_image(ROOT / "tests" / "fixtures" / "group_6face.jpg")
    faces = FacePipeline()
    face = faces.detect(photo)[0]  # the one the detector is most sure about
    crop = faces.crop(photo, face)
    photo.save(OUT / "photo.png")
    crop.save(OUT / "crop.png")

    model, meta = load_model(args.checkpoint)
    caught: dict[str, np.ndarray] = {}
    for name, layer in (("early", model.blocks[0]), ("middle", model.blocks[3])):
        layer.register_forward_hook(lambda _m, _i, out, name=name: caught.__setitem__(name, out[0].detach().numpy()))
    with torch.no_grad():
        x = to_tensor(crop, meta["preprocess"]["input_size"]).unsqueeze(0)
        features = model.forward_features(x)
        logits = model.classifier(model.global_pool(features))[0].numpy()
    grid(caught["early"], 6, 112).save(OUT / "early.png", optimize=True)
    grid(caught["middle"], 6, 112).save(OUT / "middle.png", optimize=True)
    weights = (model.classifier.weight[FAKE] - model.classifier.weight[REAL]).detach().numpy()
    cam = np.tensordot(weights, features[0].numpy(), axes=1)
    size, top = PARAMS["crop"]["size"], np.abs(cam).max()
    smooth = cv2.resize((cam / top).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    grey = np.asarray(crop.convert("L")).astype(np.float32)[..., None] / 255
    red, dark = np.clip(smooth, 0, 1)[..., None], np.clip(-smooth, 0, 1)[..., None]
    base = np.repeat(grey, 3, axis=2)
    heat = (base * (1 - red) + (np.array([0.84, 0.2, 0.12]) * (1 - grey * 0.4) + grey * 0.4) * red) * (1 - 0.65 * dark)
    Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).save(OUT / "heat.png")
    data = {
        "checkpoint_sha256": file_sha256(args.checkpoint), "width": photo.width, "height": photo.height,
        "box": [round(float(v), 1) for v in (face.x1, face.y1, face.x2, face.y2)], "confidence": round(float(face.confidence), 3),
        "eyes": [round(float(v), 1) for v in (*face.keypoints.right_eye, *face.keypoints.left_eye)],
        "channels": {k: list(v.shape) for k, v in caught.items()}, "last": list(features.shape[1:]),
        "logits": [round(float(v), 3) for v in logits], "p_fake": round(float(p_fake_from_logits(logits)), 4),
    }
    path = ROOT / "site" / "src" / "data" / "pipeline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(data))


if __name__ == "__main__":
    main()
