"""Mouth content the swap must keep: a tongue sticking out, food, a straw, the open mouth.

The 106-point landmarks only see the lips: with a tongue out the inner-lip gap stays small
(the mouth-open protection does not trigger) and InSwapper paints closed lips over the
tongue. The face parser does see it, usually as lip or inner-mouth pixels. Kept from the
target (aligned-crop space):

* inner-mouth pixels (class 11: teeth, tongue, mouth interior) inside the grown landmark
  lips, even when the mouth is only slightly open;
* lip/inner-mouth pixels *outside* the grown landmark lips that are connected to them and
  reach well beyond them (what sticks out of the mouth); a thin rim along the lips is the
  lip itself (thick lips the landmarks under-cover) and stays swapped.

The inner mouth is only pasted back (slivers below MIN_INNER_RATIO of the lips are left to
the swap); when something sticks out, the whole mouth (lips included) is kept from the
target and what sticks out is also filled before the swap.

If that area is implausibly large compared with the lips (landmarks off, e.g. a profile),
nothing is kept rather than keeping the target's lips.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from localfaceswap.analysis.landmarks import INNER_MOUTH_106, MOUTH_CORNERS_106
from localfaceswap.processing.face_shape import warp_points

INNER_MOUTH_CLASS = 11
LIP_CLASSES = (12, 13)
MOUTH_POINTS_106 = list(range(52, 72))
LIPS_MARGIN = 0.06  # landmark lips grown by this x mouth width
# A protrusion must reach this far (x mouth width) beyond the grown lips: a tongue out
# reached 0.22, the rim of thick lips the landmarks under-cover 0.11 (FFHQ / consented)
MIN_DEPTH = 0.16
MIN_AREA = 0.015  # protruding blobs smaller than this x mouth width^2 are ignored
MAX_AREA_RATIO = 2.0  # protrusion larger than this x the lips area -> landmarks off, skip
# Inner mouth smaller than this x the lips area is a sliver (teeth barely showing): pasting
# it into the swapped lips (another shape) misplaced it, so the swap renders it instead.
# FFHQ development: slivers 0.008-0.063, the smallest helpful open mouth 0.11.
MIN_INNER_RATIO = 0.08
FEATHER = 0.02  # x mouth width


def mouth_keep_mask(
    labels: np.ndarray,
    points_crop: np.ndarray,
    crop_size: int,
    min_inner_ratio: float = MIN_INNER_RATIO,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """(soft keep mask, boolean pre-swap fill mask, info) in crop space; None when empty.

    Only what sticks out of the lips is filled before the swap; the inner mouth is only
    pasted back (filling it made InSwapper redraw the lips and lowered identity).
    ``min_inner_ratio``: 0 when the swapped lips are fitted to the target's opening
    (``fit_mouth_contour``), so thin rows of teeth are kept as well.
    """
    lab = cv2.resize(
        labels.astype(np.uint8), (crop_size, crop_size), interpolation=cv2.INTER_NEAREST
    )
    mouth = np.asarray(points_crop, np.float64)[MOUTH_POINTS_106]
    width = float(np.linalg.norm(mouth.max(axis=0) - mouth.min(axis=0)))
    if width < 4:
        return None, None, {}
    lips = np.zeros((crop_size, crop_size), np.uint8)
    cv2.fillConvexPoly(lips, cv2.convexHull(np.round(mouth).astype(np.int32)), 1)
    grow = max(1, int(round(LIPS_MARGIN * width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    lips_grown = np.asarray(cv2.dilate(lips, kernel), np.uint8) > 0
    inner = (lab == INNER_MOUTH_CLASS) & lips_grown
    mouthy = np.isin(lab, (INNER_MOUTH_CLASS, *LIP_CLASSES))
    outside = (mouthy & ~lips_grown).astype(np.uint8)
    protruding = np.zeros_like(lips_grown)
    if outside.any():
        touch = np.asarray(cv2.dilate(lips_grown.astype(np.uint8), np.ones((3, 3), np.uint8)), bool)
        depth = cv2.distanceTransform((~lips_grown).astype(np.uint8), cv2.DIST_L2, 3)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
        for k in range(1, n):
            blob = comp == k
            if (
                stats[k, cv2.CC_STAT_AREA] >= MIN_AREA * width * width
                and (blob & touch).any()
                and float(depth[blob].max()) >= MIN_DEPTH * width
            ):
                protruding |= blob
    lips_area = max(float(lips.sum()), 1.0)
    if float(inner.sum()) < min_inner_ratio * lips_area:
        inner = np.zeros_like(inner)
    info = {
        "inner_mouth_px": float(inner.sum()),
        "protruding_px": float(protruding.sum()),
    }
    if protruding.sum() > MAX_AREA_RATIO * lips_area:
        return None, None, {**info, "skipped": 1.0}
    keep = inner | protruding
    if protruding.any():
        # something sticks out (tongue, food): keep the whole mouth from the target, the
        # swapped lips (another shape) around a pasted tongue looked doubled
        keep |= lips_grown
        info["whole_mouth"] = 1.0
    if not keep.any():
        return None, None, info
    sigma = max(1.0, FEATHER * width)
    soft = cv2.GaussianBlur(
        np.asarray(cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)), np.float32),
        (0, 0),
        sigma,
    )
    fill = protruding if protruding.any() else None
    return np.clip(soft, 0.0, 1.0).astype(np.float32), fill, info


# ------------------------------------------------------------------ lip contour fitting
RING_X, RING_Y = 0.85, 0.65  # fixed elliptic ring around the mouth (x mouth width)
RING_POINTS = 12
MAX_LIP_MOVE = 0.12  # per-point move limit, x mouth width (landmark failures stay local)
MIN_LIP_MOVE_PX = 0.5


def fit_mouth_contour(
    image: np.ndarray, result_points: np.ndarray, target_points: np.ndarray, strength: float
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict[str, Any]]:
    """Warp ``image`` so the swapped mouth opening (inner lips + corners) moves
    ``strength`` of the way to the target's; a ring around the mouth stays fixed.

    InSwapper renders the mouth opening partly from the source (fuller lips, a narrower
    or shifted gap): the target's teeth pasted back afterwards were then cut by the
    swapped lips (missing / gapped teeth). With the opening fitted they line up.
    """
    idx = [*MOUTH_CORNERS_106, *INNER_MOUTH_106]  # corners + the opening
    res = np.asarray(result_points, np.float64)
    tgt = np.asarray(target_points, np.float64)
    cur, goal = res[idx], tgt[idx]
    width = float(np.linalg.norm(tgt[MOUTH_CORNERS_106[0]] - tgt[MOUTH_CORNERS_106[1]]))
    info: dict[str, Any] = {}
    if width < 4.0 or strength <= 0:
        return image, None, info
    move = (goal - cur) * float(strength)
    norms = np.linalg.norm(move, axis=1)
    move *= np.minimum(1.0, MAX_LIP_MOVE * width / np.maximum(norms, 1e-9))[:, None]
    info["max_move_px"] = round(float(np.max(norms)), 2)
    info["clipped"] = bool((norms > MAX_LIP_MOVE * width).any())
    if float(np.abs(move).max()) < MIN_LIP_MOVE_PX:
        return image, None, info
    centre = tgt[MOUTH_POINTS_106].mean(axis=0)
    ang = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)
    ring = centre + width * np.stack([RING_X * np.cos(ang), RING_Y * np.sin(ang)], axis=1)
    warped, roi = warp_points(image, cur, cur + move, ring, ring)
    return warped, roi, info
