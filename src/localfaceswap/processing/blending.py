"""Inverse warp + alpha blending restricted to the face ROI.

Only pixels inside the warped crop's bounding box are recomputed; every other pixel
of the target is copied unchanged. Where the mask is 0 the target value is kept
exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from localfaceswap.analysis.alignment import apply_affine

MASK_EPSILON = 1.0 / 512.0
PROTECT_FEATHER = 0.03  # feather sigma as a fraction of the protected polygon's diagonal
TWO_BAND_STEEPNESS = 4.0  # high-frequency band switches 4x faster than the soft mask
DETAIL_MIN_UPSCALE = 1.5  # only transfer texture when the crop was clearly upscaled
DETAIL_SIGMA_FRACTION = 0.5  # fine band = details smaller than ~1 crop pixel


def warped_roi(
    inverse: np.ndarray, crop_size: int, image_hw: tuple[int, int], pad: int = 2
) -> tuple[int, int, int, int]:
    """Bounding box ``(x0, y0, x1, y1)`` of the crop mapped into the image (clipped)."""
    height, width = image_hw
    corners = np.array(
        [[0, 0], [crop_size - 1, 0], [crop_size - 1, crop_size - 1], [0, crop_size - 1]],
        dtype=np.float64,
    )
    pts = apply_affine(inverse, corners)
    x0 = int(np.clip(np.floor(pts[:, 0].min()) - pad, 0, width))
    y0 = int(np.clip(np.floor(pts[:, 1].min()) - pad, 0, height))
    x1 = int(np.clip(np.ceil(pts[:, 0].max()) + pad + 1, 0, width))
    y1 = int(np.clip(np.ceil(pts[:, 1].max()) + pad + 1, 0, height))
    return x0, y0, x1, y1


class AlphaComposer:
    """Soft-mask composition (default strategy).

    * ``two_band``: low frequencies follow the soft mask while high frequencies switch over
      a much narrower band, so the transition never shows a blurry ring where a soft
      (upscaled) face is mixed with a sharp target.
    * ``detail_transfer``: adds the target's fine texture (pores, grain) at scales the
      swap model cannot produce because its crop was upscaled to the face size.
    Where the mask is 0 the target is kept exactly in every mode.
    """

    def __init__(self, two_band: bool = False, detail_transfer: float = 0.0) -> None:
        self.two_band = two_band
        self.detail_transfer = detail_transfer

    def compose(
        self,
        target_image: np.ndarray,
        swapped_crop: np.ndarray,
        transform: np.ndarray,
        mask: np.ndarray,
        protect: Sequence[np.ndarray] = (),
    ) -> np.ndarray:
        """Return a new image; ``transform`` is the crop -> image (inverse) affine.

        ``protect`` holds polygons in *image* coordinates whose target pixels are kept
        (e.g. the inner mouth), rendered at full resolution with a soft edge.
        """
        result = target_image.copy()
        crop_size = swapped_crop.shape[0]
        x0, y0, x1, y1 = warped_roi(transform, crop_size, target_image.shape[:2])
        if x1 <= x0 or y1 <= y0:
            return result
        local = np.asarray(transform, dtype=np.float64).copy()
        local[0, 2] -= x0
        local[1, 2] -= y0
        size = (x1 - x0, y1 - y0)
        face = cv2.warpAffine(
            swapped_crop, local, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        ).astype(np.float32)
        alpha = cv2.warpAffine(
            mask.astype(np.float32),
            local,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        for polygon in protect:
            alpha = alpha * (1.0 - _polygon_alpha(polygon, (x0, y0), alpha.shape))
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha[alpha < MASK_EPSILON] = 0.0
        roi = target_image[y0:y1, x0:x1].astype(np.float32)
        # ``local`` maps crop -> image: its scale *is* the upscale (image px per crop px).
        # (It was inverted before, so two-band blending always used sigma 1 and
        # detail_transfer never ran.)
        upscale = affine_scale_of(local)
        blended = self._blend(face, roi, alpha, upscale)
        result[y0:y1, x0:x1] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        return result

    def _blend(
        self, face: np.ndarray, roi: np.ndarray, alpha: np.ndarray, upscale: float
    ) -> np.ndarray:
        a = alpha[..., None]
        if not self.two_band:
            out = face * a + roi * (1.0 - a)
        else:
            sigma = max(1.0, upscale)  # about one swap-crop pixel in image pixels
            face_low = cv2.GaussianBlur(face, (0, 0), sigma)
            roi_low = cv2.GaussianBlur(roi, (0, 0), sigma)
            a_high = np.clip((alpha - 0.5) * TWO_BAND_STEEPNESS + 0.5, 0.0, 1.0)
            a_high[alpha <= 0.0] = 0.0
            ah = a_high[..., None]
            out = (
                face_low * a
                + roi_low * (1.0 - a)
                + (face - face_low) * ah
                + (roi - roi_low) * (1.0 - ah)
            )
        if self.detail_transfer > 0.0 and upscale > DETAIL_MIN_UPSCALE:
            fine_sigma = max(0.8, DETAIL_SIGMA_FRACTION * upscale)
            fine = roi - cv2.GaussianBlur(roi, (0, 0), fine_sigma)
            out = out + fine * (self.detail_transfer * a)
        return out


def affine_scale_of(matrix: np.ndarray) -> float:
    """Isotropic scale of a 2x3 similarity transform."""
    return float(np.sqrt(abs(np.linalg.det(np.asarray(matrix, dtype=np.float64)[:, :2]))))


def _polygon_alpha(
    polygon: np.ndarray, origin: tuple[int, int], shape: tuple[int, ...]
) -> np.ndarray:
    """Soft filled polygon (float32 in [0, 1]) in ROI coordinates."""
    pts = np.asarray(polygon, dtype=np.float64) - np.array(origin, dtype=np.float64)
    canvas = np.zeros(shape[:2], dtype=np.float32)
    cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 1.0)
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    sigma = max(1.0, PROTECT_FEATHER * diag)
    # grow by the feather width first: otherwise alpha is only 0.5 on the polygon edge and
    # the teeth next to the lips get swapped (FFHQ open mouths: teeth dE 3.87 -> 1.31)
    grow = max(1, int(round(sigma)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    canvas = np.asarray(cv2.dilate(canvas, kernel), dtype=np.float32)
    return np.clip(cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma), 0.0, 1.0)
