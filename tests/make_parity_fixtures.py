"""Forty pictures with drawn faces, and the scores PyTorch gives them. The website must agree.

    python tests/make_parity_fixtures.py --checkpoint checkpoints/efficientnet_b0/best.pth

The pictures only have to be made once. The scores must be made again for every new checkpoint.
The faces are drawings from this repository, so there is no licence and nobody to ask.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from training.evaluate import calibration_settings

from deepfake_recognition.checkpoint import file_sha256, load_model
from deepfake_recognition.labels import p_fake_from_logits
from deepfake_recognition.preprocess import load_image, to_tensor
from deepfake_recognition.utils.face_pipeline import FacePipeline
from tests.conftest import drawn_photo

FOLDER = ROOT / "site" / "tests" / "fixtures" / "parity"


def picture(index: int) -> tuple[Image.Image, str]:
    """A mix of sizes, angles, light and formats."""
    rng = np.random.default_rng(index)
    image = drawn_photo(index, fake=index % 2 == 1)
    kind = index % 8
    if kind == 1:
        image = image.rotate(float(rng.uniform(-20, 20)), Image.BICUBIC, fillcolor=(230, 230, 230))
    elif kind == 2:
        image = image.resize((int(rng.integers(900, 1500)),) * 2, Image.BICUBIC)
    elif kind == 3:
        image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(0.6, 1.2)))
    elif kind == 4:  # a small face in a large photo, which needs the search tiles
        photo = Image.new("RGB", (1700, 1300), (205, 210, 215))
        photo.paste(image, (int(rng.integers(0, 1000)), int(rng.integers(0, 600))))
        image = photo
    elif kind == 5:  # two faces
        photo = Image.new("RGB", (1200, 640), (230, 230, 230))
        photo.paste(image.crop((20, 0, 620, 640)), (0, 0))
        photo.paste(drawn_photo(index + 100, fake=False).crop((20, 0, 620, 640)), (600, 0))
        image = photo
    elif kind == 6:
        image = image.crop((60, 90, 600, 560))
    return image, "jpg" if index % 3 == 0 else "png"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    model, meta = load_model(args.checkpoint)
    temperature = calibration_settings(args.checkpoint, file_sha256(args.checkpoint))["temperature"]
    faces, size = FacePipeline(), meta["preprocess"]["input_size"]
    expected = {}
    for index in range(40):
        image, suffix = picture(index)
        path = FOLDER / f"{index:02d}.{suffix}"
        if not path.exists():
            image.save(path, quality=92) if suffix == "jpg" else image.save(path, optimize=True)
        photo = load_image(path)
        found, crops = faces.process(photo)
        with torch.no_grad():
            logits = [model(to_tensor(c, size).unsqueeze(0))[0].numpy() for c in crops]
        expected[path.name] = [
            {"box": [round(v, 2) for v in (f.x1, f.y1, f.x2, f.y2)], "logits": [round(float(v), 5) for v in z],
             "p_fake": round(float(p_fake_from_logits(z / temperature)), 6)}
            for f, z in zip(found, logits)
        ]
    (FOLDER / "expected.json").write_text(json.dumps(
        {"checkpoint_sha256": file_sha256(args.checkpoint), "images": expected}, indent=1) + "\n", encoding="utf-8")
    scores = [f["p_fake"] for v in expected.values() for f in v]
    print(f"{len(expected)} pictures, {len(scores)} faces, p_fake from {min(scores):.3f} to {max(scores):.3f}")


if __name__ == "__main__":
    main()
