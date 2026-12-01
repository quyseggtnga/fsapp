"""Landmark-based similarity alignment with explicit forward/inverse transforms.

Convention: ``forward`` maps image coordinates -> crop coordinates and is used with
``cv2.warpAffine`` *without* ``WARP_INVERSE_MAP``; ``inverse`` maps crop -> image.
"""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.exceptions import FaceNotFoundError
from localfaceswap.types import AlignedFace

# ArcFace 5-point template for a 112x112 crop (left eye, right eye, nose, mouth L/R).
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def arcface_template(crop_size: int) -> np.ndarray:
    """ArcFace template scaled to ``crop_size`` (insightface ``estimate_norm`` convention)."""
    if crop_size % 112 == 0:
        ratio, diff_x = crop_size / 112.0, 0.0
    elif crop_size % 128 == 0:
        ratio = crop_size / 128.0
        diff_x = 8.0 * ratio
    else:
        raise ValueError(f"crop_size {crop_size} must be a multiple of 112 or 128")
    template = ARCFACE_TEMPLATE_112 * ratio
    template[:, 0] += diff_x
    return template.astype(np.float32)


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama, no reflection) mapping src -> dst.

    Returns a 2x3 float64 matrix.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 2:
        raise ValueError("src and dst must both be (N>=2, 2) arrays")
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_d = src - src_mean
    dst_d = dst - dst_mean
    src_var = (src_d**2).sum() / n
    if src_var < 1e-12:
        raise ValueError("degenerate source points")
    cov = dst_d.T @ src_d / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[1] = -1.0
    rotation = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / src_var)
    translation = dst_mean - scale * rotation @ src_mean
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = translation
    return matrix


def invert_affine(matrix: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(np.asarray(matrix, dtype=np.float64))


def apply_affine(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    return pts @ matrix[:, :2].T + matrix[:, 2]


def crop_valid_mask(inverse: np.ndarray, crop_size: int, image_hw: tuple[int, int]) -> np.ndarray:
    """1.0 where a crop pixel samples inside the original image, else 0.0."""
    height, width = image_hw
    ys, xs = np.mgrid[0:crop_size, 0:crop_size].astype(np.float64)
    img_x = inverse[0, 0] * xs + inverse[0, 1] * ys + inverse[0, 2]
    img_y = inverse[1, 0] * xs + inverse[1, 1] * ys + inverse[1, 2]
    inside = (img_x >= 0) & (img_x <= width - 1) & (img_y >= 0) & (img_y <= height - 1)
    return inside.astype(np.float32)


# Pre-shrink with area averaging when the crop is this much smaller than the face, so the
# bilinear warp does not alias (grainy/broken crops from large faces).
ANTIALIAS_MIN_DOWNSCALE = 1.5


def affine_scale(matrix: np.ndarray) -> float:
    """Isotropic scale factor of a similarity transform."""
    return float(np.sqrt(abs(np.linalg.det(np.asarray(matrix, dtype=np.float64)[:, :2]))))


def _warp(image: np.ndarray, matrix: np.ndarray, crop_size: int) -> np.ndarray:
    # Crop pixels outside the image (a face cut by the frame) repeat the border pixels:
    # black padding made the models invent dark eyes/hair at the cut edge. FFHQ faces cut by
    # the left/top border (24 cases): dE to the full-image swap at the cut edge 6.99 -> 5.52
    # (reflect 5.86 duplicated glasses frames). ``valid_mask`` still marks these pixels.
    return np.asarray(
        cv2.warpAffine(
            image,
            matrix,
            (crop_size, crop_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    )


def _warp_antialiased(
    image_rgb: np.ndarray, forward: np.ndarray, inverse: np.ndarray, crop_size: int
) -> np.ndarray:
    """``warpAffine`` with area pre-filtering for strong downscaling (same geometry)."""
    scale = affine_scale(forward)
    if scale <= 0 or 1.0 / scale < ANTIALIAS_MIN_DOWNSCALE:
        return _warp(image_rgb, forward, crop_size)
    height, width = image_rgb.shape[:2]
    corners = np.array([[0, 0], [crop_size, 0], [crop_size, crop_size], [0, crop_size]], float)
    pts = apply_affine(inverse, corners)
    margin = 2.0 / scale
    x0 = int(np.clip(np.floor(pts[:, 0].min() - margin), 0, width))
    y0 = int(np.clip(np.floor(pts[:, 1].min() - margin), 0, height))
    x1 = int(np.clip(np.ceil(pts[:, 0].max() + margin), 0, width))
    y1 = int(np.clip(np.ceil(pts[:, 1].max() + margin), 0, height))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return _warp(image_rgb, forward, crop_size)
    small_w = max(1, int(round((x1 - x0) * scale)))
    small_h = max(1, int(round((y1 - y0) * scale)))
    small = cv2.resize(image_rgb[y0:y1, x0:x1], (small_w, small_h), interpolation=cv2.INTER_AREA)
    sx, sy = (x1 - x0) / small_w, (y1 - y0) / small_h
    # small-image coords -> original image coords -> crop coords
    to_image = np.array([[sx, 0.0, x0 + 0.5 * sx - 0.5], [0.0, sy, y0 + 0.5 * sy - 0.5], [0, 0, 1]])
    combined = np.asarray(forward, dtype=np.float64) @ to_image
    return _warp(small, combined, crop_size)


def align_face(
    image_rgb: np.ndarray, landmarks: np.ndarray, template: np.ndarray, crop_size: int
) -> AlignedFace:
    """Warp the face to the canonical crop. Does not modify ``image_rgb``."""
    try:
        forward = estimate_similarity(landmarks, template)
    except ValueError as exc:
        raise FaceNotFoundError("face landmarks are degenerate; cannot align") from exc
    if not np.all(np.isfinite(forward)):
        raise FaceNotFoundError("face alignment produced a non-finite transform")
    inverse = invert_affine(forward)
    crop = _warp_antialiased(image_rgb, forward, inverse, crop_size)
    height, width = image_rgb.shape[:2]
    return AlignedFace(
        crop=crop,
        forward=forward,
        inverse=inverse,
        crop_size=crop_size,
        image_size=(height, width),
        valid_mask=crop_valid_mask(inverse, crop_size, (height, width)),
    )
