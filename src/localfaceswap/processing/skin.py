"""Per-face skin colour model and the edge guard that stops swaps bleeding off the face.

The landmark mask is deliberately grown beyond the jaw contour (better identity) and the
face-shape morph moves that contour. Wherever the grown band lies over hair, dark
background or clothes, the swap would paint skin there. The guard keeps the full swap in
the face core and, in the band outside it, scales the mask by the probability that the
*target* pixel is skin (robust LAB model fitted on the same face's cheeks/forehead).
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106

# 106-point groups excluded from skin sampling (eyes, brows, mouth).
_EYE_L = list(range(33, 43))
_EYE_R = list(range(87, 97))
_BROW_L = list(range(43, 52))
_BROW_R = list(range(97, 106))
_MOUTH = list(range(52, 72))
FOREHEAD_LIFT = 0.35
# Likelihood ramp on the robust distance: <= DIST_SKIN -> skin (1), >= DIST_NOT_SKIN -> 0.
DIST_SKIN = 2.5
DIST_NOT_SKIN = 4.5
LIGHTNESS_WEIGHT = 0.5  # shading varies a lot on skin; chroma is more discriminative
SCALE_FLOOR = np.array([4.0, 2.5, 2.5], dtype=np.float32)  # LAB units
MIN_SAMPLES = 150
# The forehead guard starts this many inter-ocular distances above the highest brow point
# and ramps in over the same distance (keeps the brows themselves fully swapped).
FOREHEAD_GUARD_MARGIN = 0.12


def face_polygon(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    chin = pts[JAW_CONTOUR_106[len(JAW_CONTOUR_106) // 2]]
    brow = pts[EYEBROWS_106].mean(axis=0)
    poly = np.vstack([pts[JAW_CONTOUR_106], pts[EYEBROWS_106] + (brow - chin) * FOREHEAD_LIFT])
    return cv2.convexHull(np.round(poly).astype(np.int32))


def _iod(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(points)[38] - np.asarray(points)[88]))


def skin_sample_mask(
    points: np.ndarray, shape: tuple[int, ...], shrink: float = 0.15
) -> np.ndarray:
    """uint8 mask of cheeks/forehead/nose (face hull shrunk by ``shrink`` inter-ocular
    distances, eyes/brows/mouth removed)."""
    iod = max(_iod(points), 1.0)
    hull = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(hull, face_polygon(points), 1)
    steps = int(round(shrink * iod))
    mask = (
        np.asarray(cv2.erode(hull, np.ones((3, 3), np.uint8), iterations=steps), np.uint8)
        if steps > 0
        else hull
    )
    grow = max(1, int(round(0.08 * iod)))
    for group in (_EYE_L, _EYE_R, _BROW_L, _BROW_R, _MOUTH):
        hole = np.zeros_like(mask)
        cv2.fillConvexPoly(hole, cv2.convexHull(np.round(points[group]).astype(np.int32)), 1)
        mask[cv2.dilate(hole, np.ones((3, 3), np.uint8), iterations=grow) > 0] = 0
    return mask


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


class SkinModel:
    def __init__(self, median: np.ndarray, scale: np.ndarray) -> None:
        self.median = median.astype(np.float32)
        self.scale = np.maximum(scale.astype(np.float32), SCALE_FLOOR)

    @classmethod
    def fit(cls, rgb: np.ndarray, sample_mask: np.ndarray) -> SkinModel | None:
        px = _lab(rgb)[sample_mask > 0]
        if len(px) < MIN_SAMPLES:
            return None
        median = np.median(px, axis=0)
        mad = np.median(np.abs(px - median), axis=0) * 1.4826
        return cls(median, mad)

    def likelihood(self, rgb: np.ndarray) -> np.ndarray:
        z = (_lab(rgb) - self.median) / self.scale
        z[..., 0] *= LIGHTNESS_WEIGHT
        dist = np.sqrt((z * z).sum(axis=-1))
        return np.clip((DIST_NOT_SKIN - dist) / (DIST_NOT_SKIN - DIST_SKIN), 0.0, 1.0).astype(
            np.float32
        )


def guard_mask(
    mask: np.ndarray,
    crop_rgb: np.ndarray,
    points_crop: np.ndarray,
    feather_strength: float,
    parsed_skin: np.ndarray | None = None,
) -> np.ndarray:
    """Keep ``mask`` in the face core; outside it, scale by the target's skin likelihood."""
    model = SkinModel.fit(crop_rgb, skin_sample_mask(points_crop, crop_rgb.shape))
    if model is None:
        return mask
    size = crop_rgb.shape[0]
    core = np.zeros(crop_rgb.shape[:2], dtype=np.float32)
    cv2.fillConvexPoly(core, face_polygon(points_crop), 1.0)
    sigma = max(1.0, feather_strength * size / 3.0)
    eroded = cv2.erode(core, np.ones((3, 3), np.uint8), iterations=max(1, int(round(0.5 * sigma))))
    core_soft = np.asarray(cv2.GaussianBlur(eroded, (0, 0), sigmaX=max(1.0, 0.5 * sigma)))
    # Forehead/temple band (above the brows): hair, fringes and hats often cover it and
    # the landmark hull includes it, so it is guarded too. Eyes, brows, nose, mouth and
    # jaw stay fully swapped (no identity loss, no kept beard rim).
    brow_top = float(np.asarray(points_crop)[EYEBROWS_106][:, 1].min())
    margin = FOREHEAD_GUARD_MARGIN * max(_iod(points_crop), 1.0)
    rows = np.arange(crop_rgb.shape[0], dtype=np.float32)[:, None]
    upper = np.clip((brow_top - margin - rows) / max(margin, 1.0), 0.0, 1.0)
    trusted = core_soft * (1.0 - upper)  # fully swapped regardless of colour
    skin = cv2.GaussianBlur(model.likelihood(crop_rgb), (0, 0), sigmaX=1.0)
    if parsed_skin is not None:  # semantic cue: catches skin-coloured (e.g. blond) hair
        skin = np.minimum(skin, parsed_skin)
    return (mask * (trusted + (1.0 - trusted) * skin)).astype(np.float32)


def outward_gate(
    image_rgb: np.ndarray, points: np.ndarray
) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
    """Factor in [0, 1] per contour point limiting *outward* moves to skin-like pixels."""
    model = SkinModel.fit(image_rgb, skin_sample_mask(points, image_rgb.shape))
    if model is None:
        return None
    height, width = image_rgb.shape[:2]
    center = np.asarray(points, dtype=np.float64)[JAW_CONTOUR_106].mean(axis=0)

    def gate(start: np.ndarray, end: np.ndarray) -> np.ndarray:
        factors = np.ones(len(start), dtype=np.float64)
        for i, (a, b) in enumerate(zip(start, end, strict=True)):
            move = b - a
            if float(np.dot(move, a - center)) <= 0 or float(np.linalg.norm(move)) < 0.5:
                continue  # inward (or no) motion is always allowed
            samples = a + move * np.array([[0.25], [0.5], [0.75], [1.0], [1.25]])
            xs = np.clip(np.round(samples[:, 0]).astype(int), 0, width - 1)
            ys = np.clip(np.round(samples[:, 1]).astype(int), 0, height - 1)
            factors[i] = float(model.likelihood(image_rgb[ys, xs][None])[0].min())
        return factors

    return gate


def local_color_weights(
    swapped_crop: np.ndarray, target_crop: np.ndarray, points_crop: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """Skin sample weights (swapped, target) over the whole face up to its edge."""
    region = skin_sample_mask(points_crop, target_crop.shape, shrink=0.0).astype(np.float32)
    core = skin_sample_mask(points_crop, target_crop.shape)
    target_model = SkinModel.fit(target_crop, core)
    swapped_model = SkinModel.fit(swapped_crop, core)
    if target_model is None or swapped_model is None:
        return None
    return (
        region * swapped_model.likelihood(swapped_crop),
        region * target_model.likelihood(target_crop),
    )
