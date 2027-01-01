"""Make tests/fixtures/two_faces.webm, a three second clip of the drawn two-face picture.

    python tests/make_video_fixture.py
"""
from pathlib import Path

import cv2

FIXTURES = Path(__file__).parent / "fixtures"


def main() -> None:
    picture = cv2.imread(str(FIXTURES / "group_2face.jpg"))
    height, width = picture.shape[:2]
    video = cv2.VideoWriter(str(FIXTURES / "two_faces.webm"), cv2.VideoWriter_fourcc(*"VP80"), 8, (width, height))
    for _ in range(24):
        video.write(picture)
    video.release()


if __name__ == "__main__":
    main()
