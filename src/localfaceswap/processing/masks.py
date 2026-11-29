"""Soft face masks in aligned-crop space (float32 in [0, 1]).

Masks are generated in canonical crop coordinates, so feathering scales with face
size automatically after inverse warping. The crop border is always 0, which
guarantees no hard/black seams after warping back.
"""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.exceptions import ConfigError

# Ellipse geometry relative to the ArcFace-aligned crop (initial values, uncalibrated).
ELLIPSE_CENTER = (0.5, 0.53)
ELLIPSE_AXES = (0.40, 0.47)


def _finalize(mask: np.ndarray) -> np.ndarray:
    peak = float(mask.max())
    if peak > 0:
        mask = mask / peak  # interior stays fully opaque even with strong feathering
    mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
    mask[0, :] = 0.0
    mask[-1, :] = 0.0
    mask[:, 0] = 0.0
    mask[:, -1] = 0.0
    return mask


def soft_mask(crop_size: int, feather_strength: float) -> np.ndarray:
    """Face-region box inset by ``feather_strength * crop_size`` with Gaussian feathering."""
    inset = max(1, int(round(feather_strength * crop_size)))
    if 2 * inset >= crop_size:
        raise ConfigError("feather_strength too large for the crop size")
    box = np.zeros((crop_size, crop_size), dtype=np.float32)
    box[inset:-inset, inset:-inset] = 1.0
    sigma = max(1.0, inset / 2.0)
    return _finalize(cv2.GaussianBlur(box, (0, 0), sigmaX=sigma, sigmaY=sigma))


def ellipse_mask(crop_size: int, feather_strength: float) -> np.ndarray:
    """Soft elliptical face mask (Fast profile)."""
    shape = np.zeros((crop_size, crop_size), dtype=np.float32)
    center = (int(round(ELLIPSE_CENTER[0] * crop_size)), int(round(ELLIPSE_CENTER[1] * crop_size)))
    feather = feather_strength * crop_size
    axes = (
        max(1, int(round(ELLIPSE_AXES[0] * crop_size - feather / 2))),
        max(1, int(round(ELLIPSE_AXES[1] * crop_size - feather / 2))),
    )
    cv2.ellipse(shape, center, axes, 0, 0, 360, 1.0, thickness=-1)
    sigma = max(1.0, feather / 2.0)
    return _finalize(cv2.GaussianBlur(shape, (0, 0), sigmaX=sigma, sigmaY=sigma))


# Forehead extension above the brows, as a fraction of the chin->brow distance.
FOREHEAD_LIFT = 0.35
# Mask edge placement relative to the jaw contour, in units of the feather sigma
# (negative = erode inward, positive = grow outward). Development-set A/B (50 pairs):
# -1 -> identity proxy 0.734, 0 -> 0.825, +1 -> 0.869 (static soft box: 0.851).
EDGE_SHIFT = 1.0


def landmark_mask(
    points_crop: np.ndarray,
    contour: list[int],
    brows: list[int],
    crop_size: int,
    feather_strength: float,
    edge_shift: float = EDGE_SHIFT,
) -> np.ndarray:
    """Soft mask from the 106-point jaw contour + brows lifted to cover the forehead.

    ``points_crop`` are landmarks already mapped into aligned-crop coordinates.
    """
    pts = np.asarray(points_crop, dtype=np.float64)
    chin = pts[contour[len(contour) // 2]]
    brow = pts[brows].mean(axis=0)
    lift = (brow - chin) * FOREHEAD_LIFT
    polygon = np.vstack([pts[contour], pts[brows] + lift])
    hull = cv2.convexHull(np.round(polygon).astype(np.int32))
    shape = np.zeros((crop_size, crop_size), dtype=np.float32)
    cv2.fillConvexPoly(shape, hull, 1.0)
    sigma = max(1.0, feather_strength * crop_size / 3.0)
    steps = int(round(abs(edge_shift) * sigma))
    kernel = np.ones((3, 3), np.uint8)
    if steps and edge_shift < 0:
        shape = np.asarray(cv2.erode(shape, kernel, iterations=steps), dtype=np.float32)
    elif steps:
        shape = np.asarray(cv2.dilate(shape, kernel, iterations=steps), dtype=np.float32)
    return _finalize(cv2.GaussianBlur(shape, (0, 0), sigmaX=sigma, sigmaY=sigma))


def generate_mask(mode: str, crop_size: int, feather_strength: float) -> np.ndarray:
    """Static (landmark-independent) masks. ``landmark`` masks use ``landmark_mask``."""
    if mode == "soft":
        return soft_mask(crop_size, feather_strength)
    if mode == "ellipse":
        return ellipse_mask(crop_size, feather_strength)
    raise ConfigError(f"unsupported mask mode '{mode}'")
