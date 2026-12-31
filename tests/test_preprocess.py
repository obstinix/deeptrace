"""The shared preprocessing: geometry, resizing, decoding and face detection."""
import hashlib
import io

import numpy as np
import pytest
from PIL import Image

from deepfake_recognition import preprocess as pre
from deepfake_recognition.utils.face_pipeline import FacePipeline, _model_bytes, detection_windows
from tests.conftest import drawn_photo


@pytest.mark.parametrize("left, right", [((100, 120), (160, 120)), ((300, 90), (340, 150)), ((60, 80), (20, 78))])
def test_eyes_land_on_their_targets(left, right):
    matrix = pre.align_matrix(left, right)
    crop = pre.PARAMS["crop"]
    for eye, x in ((left, crop["eye_left_x"]), (right, crop["eye_right_x"])):
        assert np.allclose(matrix @ [*eye, 1], [x * pre.CROP_SIZE, crop["eye_y"] * pre.CROP_SIZE])


def test_warp_without_movement_returns_the_same_pixels():
    image = np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    assert np.array_equal(pre.warp(image, np.array([[1.0, 0, 0], [0, 1.0, 0]]), 40), image)


def test_warp_mirrors_at_the_border():
    image = np.arange(10, dtype=np.uint8)[None, :, None].repeat(10, 0).repeat(3, 2)
    shifted = pre.warp(image, np.array([[1.0, 0, 3], [0, 1.0, 0]]), 10)
    assert shifted[0, :, 0].tolist() == [3, 2, 1, 0, 1, 2, 3, 4, 5, 6]


def test_warp_averages_when_shrinking():
    """One-pixel stripes must become grey, not alias into solid black or white."""
    image = np.zeros((1200, 1200, 3), dtype=np.uint8)
    image[:, ::2] = 255
    small = pre.warp(image, np.array([[0.1, 0, 0], [0, 0.1, 0]]), 120)
    assert np.abs(small.astype(int) - 128).max() <= 1


def test_resize_matches_pillow():
    crop = drawn_photo(1, fake=False).resize((320, 320))
    for size in (224, 300, 320):
        mean, std = (np.array(pre.PARAMS["input"][k])[:, None, None] for k in ("mean", "std"))
        ours = (pre.to_input(crop, size) * std + mean) * 255
        pillow = np.asarray(crop.resize((size, size), Image.BILINEAR)).transpose(2, 0, 1)
        assert ours.shape == (3, size, size) and np.abs(ours - pillow).max() < 1.5


def test_load_image_applies_rotation_and_fills_transparency():
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.new("RGB", (40, 20)).save(buffer, "JPEG", exif=exif)
    assert pre.load_image(buffer.getvalue()).size == (20, 40)
    clear = pre.load_image(Image.new("RGBA", (4, 4), (255, 0, 0, 0)))
    assert clear.mode == "RGB" and clear.getpixel((0, 0)) == (255, 255, 255)


def test_detector_file_matches_its_recorded_hash():
    assert hashlib.sha256(_model_bytes()).hexdigest() == pre.PARAMS["detector"]["sha256"]


def test_windows_cover_large_photos_only():
    assert detection_windows(500, 400) == [(0, 0, 500, 400)]
    windows = detection_windows(2000, 1000)
    covered = np.zeros((1000, 2000), dtype=bool)
    for x1, y1, x2, y2 in windows[1:]:
        assert 0 <= x1 < x2 <= 2000 and 0 <= y1 < y2 <= 1000
        covered[y1:y2, x1:x2] = True
    assert covered.all()


def test_finds_a_small_face_in_a_large_photo_once(faces):
    face = drawn_photo(3, fake=False)
    photo = Image.new("RGB", (2400, 1800), (200, 200, 200))
    photo.paste(face, (1500, 900))
    (found,) = faces.detect(photo)
    assert abs((found.x1 + found.x2) / 2 - 1820) < 40


def test_photo_without_a_face_gives_nothing(faces):
    assert faces.process(Image.open("tests/fixtures/group_noface.jpg")) == ([], [])


def test_group_photo(faces):
    detections, crops = faces.process(Image.open("tests/fixtures/group_6face.jpg"))
    assert len(detections) == 6 and all(c.size == (320, 320) for c in crops)
    limited = FacePipeline(max_faces=2)
    assert len(limited.detect(Image.open("tests/fixtures/group_6face.jpg"))) == 2
    limited.close()
