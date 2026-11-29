import random

import numpy as np
import pytest

from localfaceswap.core.selection import select_face, sort_faces
from localfaceswap.exceptions import (
    AmbiguousFaceError,
    FaceNotFoundError,
    InvalidFaceSelectionError,
)
from localfaceswap.types import DetectedFace


def face(x1, y1, x2, y2):
    return DetectedFace(
        bbox=(x1, y1, x2, y2), landmarks=np.zeros((5, 2), np.float32), confidence=0.9
    )


FACES = [face(0, 0, 50, 50), face(300, 0, 400, 100), face(100, 100, 170, 170)]


def test_sort_is_independent_of_detector_order():
    expected = [f.bbox for f in sort_faces(FACES)]
    for seed in range(5):
        shuffled = FACES[:]
        random.Random(seed).shuffle(shuffled)
        assert [f.bbox for f in sort_faces(shuffled)] == expected
    assert expected[0] == (300, 0, 400, 100)  # largest first


def test_index_selection_and_bounds():
    idx, chosen = select_face(FACES, mode="index", index=2, image_hw=(500, 500), role="target")
    assert idx == 2 and chosen.bbox == (0, 0, 50, 50)
    for bad in (3, -1):
        with pytest.raises(InvalidFaceSelectionError):
            select_face(FACES, mode="index", index=bad, image_hw=(500, 500), role="target")


def test_no_faces():
    with pytest.raises(FaceNotFoundError):
        select_face([], mode="index", index=0, image_hw=(10, 10), role="source")


def test_largest_and_ambiguity():
    _, chosen = select_face(FACES, mode="largest", index=0, image_hw=(500, 500), role="t")
    assert chosen.bbox == (300, 0, 400, 100)
    with pytest.raises(AmbiguousFaceError):
        select_face(
            [face(0, 0, 100, 100), face(200, 0, 300, 100)],
            mode="largest",
            index=0,
            image_hw=(500, 500),
            role="t",
        )


def test_center_and_ambiguity():
    _, chosen = select_face(FACES, mode="center", index=0, image_hw=(270, 270), role="t")
    assert chosen.bbox == (100, 100, 170, 170)
    with pytest.raises(AmbiguousFaceError):
        select_face(
            [face(0, 40, 20, 60), face(80, 40, 100, 60)],
            mode="center",
            index=0,
            image_hw=(100, 100),
            role="t",
        )


def test_unknown_mode():
    with pytest.raises(InvalidFaceSelectionError):
        select_face(FACES, mode="random", index=0, image_hw=(10, 10), role="t")
