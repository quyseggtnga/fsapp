"""Deterministic face ordering and selection.

Faces are ordered by bounding-box area (descending), ties broken by ``x1`` then
``y1``. Index 0 is therefore the largest face, independent of detector output order.
"""

from __future__ import annotations

import math

from localfaceswap.exceptions import (
    AmbiguousFaceError,
    FaceNotFoundError,
    InvalidFaceSelectionError,
)
from localfaceswap.types import DetectedFace

AMBIGUITY_TOLERANCE = 0.01  # relative; initial value


def sort_faces(faces: list[DetectedFace]) -> list[DetectedFace]:
    return sorted(faces, key=lambda f: (-f.area, f.bbox[0], f.bbox[1]))


def _center_distance(face: DetectedFace, image_hw: tuple[int, int]) -> float:
    height, width = image_hw
    cx = (face.bbox[0] + face.bbox[2]) / 2.0
    cy = (face.bbox[1] + face.bbox[3]) / 2.0
    return math.hypot(cx - width / 2.0, cy - height / 2.0)


def select_face(
    faces: list[DetectedFace],
    *,
    mode: str,
    index: int,
    image_hw: tuple[int, int],
    role: str,
) -> tuple[int, DetectedFace]:
    """Return ``(index_in_sorted_list, face)``; never chooses arbitrarily."""
    ordered = sort_faces(faces)
    if not ordered:
        raise FaceNotFoundError(f"no valid face found in the {role} image")
    if mode == "index":
        if index < 0 or index >= len(ordered):
            raise InvalidFaceSelectionError(
                f"{role} face index {index} is out of range ({len(ordered)} face(s) found)"
            )
        return index, ordered[index]
    if mode == "largest":
        if len(ordered) > 1:
            top, second = ordered[0].area, ordered[1].area
            if top - second <= AMBIGUITY_TOLERANCE * top:
                raise AmbiguousFaceError(
                    f"{role} image has faces of near-equal size; use an explicit face index"
                )
        return 0, ordered[0]
    if mode == "center":
        dists = [_center_distance(f, image_hw) for f in ordered]
        best = min(range(len(ordered)), key=lambda i: (dists[i], i))
        others = [d for i, d in enumerate(dists) if i != best]
        diag = math.hypot(*image_hw)
        if others and min(others) - dists[best] <= AMBIGUITY_TOLERANCE * diag:
            raise AmbiguousFaceError(
                f"{role} image has faces equally close to the center; use an explicit face index"
            )
        return best, ordered[best]
    raise InvalidFaceSelectionError(f"unsupported face selection mode '{mode}'")
