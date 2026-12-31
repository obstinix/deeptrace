"""Draw the test exposures on the website's film strip. No photos and no people: everything is computed.

Each one shows what a lens of the loupe is for. Run: python scripts/make_test_exposures.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "site" / "public" / "samples"
W, H = 960, 640
Y, X = np.mgrid[0:H, 0:W].astype(np.float64)


def landscape(seed: int, grain: float = 3.0) -> np.ndarray:
    """Layers of hills in mist with film grain."""
    rng = np.random.default_rng(seed)
    t = Y[..., None] / H
    image = (1 - t) * np.array([176, 196, 202]) + t * np.array([226, 222, 206])
    for layer in range(6):
        base = H * (0.38 + 0.11 * layer)
        ridge = base + sum(rng.uniform(8, 34) / (k + 1) ** 0.7 * np.sin(X / W * np.pi * (k + 1) * rng.uniform(1, 2.4) + rng.uniform(0, 6.3)) for k in range(7))
        ridge += np.interp(np.arange(W), np.arange(0, W + 3, 3), rng.normal(0, 1.5 + layer, W // 3 + 1))[None, :]
        depth = (layer + 1) / 6
        tone = np.array([150, 170, 172]) * (1 - depth) + np.array([28, 40, 40]) * depth
        texture = np.asarray(Image.fromarray(rng.normal(128, 40, (H // 2, W // 2)).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), float) - 128
        image = np.where((Y > ridge)[..., None], tone + texture[..., None] * 0.10 * depth, image)
    return image + rng.normal(0, grain, (H, W, 1)) + rng.normal(0, grain / 3, (H, W, 3))


def to_image(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))


def jpeg(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")


def chart() -> Image.Image:
    """Siemens star, line pairs and a grey scale: for looking at single pixels."""
    a = np.full((H, W, 3), 236.0)
    r, angle = np.hypot(X - 300, Y - 320), np.arctan2(Y - 320, X - 300)
    a[r < 250] = np.where(np.sin(angle * 48)[r < 250, None] > 0, 24, 236)
    a[r < 14] = (214, 51, 31)
    for i, period in enumerate((2, 3, 4, 6, 8, 12)):
        rows = slice(70 + i * 62, 112 + i * 62)
        a[rows, 610:890] = np.where((X[rows, 610:890] % period) < period / 2, 24, 236)[..., None]
    for i in range(10):
        a[480:560, 610 + i * 28:638 + i * 28] = 24 + i * 23.5
    return to_image(a)


def pasted() -> Image.Image:
    """A scene saved twice, with a piece of forest copied from the untouched original over it."""
    original = to_image(landscape(4))
    scene = jpeg(jpeg(original, 60), 60)
    patch = original.crop((90, 455, 330, 600))
    mask = Image.new("L", patch.size, 0)
    mask.paste(255, (10, 10, patch.width - 10, patch.height - 10))
    scene.paste(patch, (540, 455), mask.filter(ImageFilter.GaussianBlur(4)))
    return scene


def upscaled() -> Image.Image:
    """Left half as exposed, right half enlarged the way simple generators do, which leaves a grid."""
    a = landscape(6, grain=6)
    small = a[::2, ::2]
    grid = np.zeros_like(a)
    grid[::2, ::2], grid[1::2, ::2], grid[::2, 1::2], grid[1::2, 1::2] = small * 1.05, small * 0.99, small * 0.99, small * 0.97
    a[:, W // 2:] = grid[:, W // 2:]
    return to_image(a)


def smoothed() -> Image.Image:
    """Film grain everywhere except one area that was retouched."""
    image = to_image(landscape(2, grain=9))
    soft = image.filter(ImageFilter.GaussianBlur(1.3))
    mask = Image.fromarray(((np.hypot((X - 610) / 1.35, Y - 330) < 120) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))
    return Image.composite(soft, image, mask)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, image, options in (
        ("chart.png", chart(), {"optimize": True}), ("pasted.jpg", pasted(), {"quality": 95, "subsampling": 0}),
        ("upscaled.jpg", upscaled(), {"quality": 96, "subsampling": 0}), ("retouched.jpg", smoothed(), {"quality": 94, "subsampling": 0}),
    ):
        image.save(OUT / name, **options)
        print(name, (OUT / name).stat().st_size)
    (OUT / "SOURCES.md").write_text(
        "# Sample pictures\n\nEvery picture here is drawn by `scripts/make_test_exposures.py`. None shows a person or a real place,\n"
        "and all are free to use under the licence of this repository.\n\nPhotos of people may only be added with their "
        "permission. Record the owner, the licence and the consent here.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
