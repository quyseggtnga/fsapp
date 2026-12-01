"""Skin texture from the target after the swap/restoration (large, upscaled faces).

InSwapper renders a 128 px face (GPEN at most 512 px). On a close-up the face is upscaled
~10x, so the swapped skin is a smooth, plastic surface next to the sharp target skin,
hands and hair around it: the face looks broken into patches. Here the finest band of the
target (pores, grain; Gaussian band below ``sigma`` image px) replaces the same band of the
result on the target's *skin* only (face-parser skin/nose). Eyes, brows and lips are left
out so the target's features do not show through (a whole-face detail transfer did that).
"""

from __future__ import annotations

import cv2
import numpy as np


def transfer_skin_texture(
    result: np.ndarray, target: np.ndarray, alpha: np.ndarray, sigma: float, strength: float
) -> np.ndarray:
    """``result`` with the target's fine band where ``alpha`` (skin, 0..1) > 0."""
    ys, xs = np.nonzero(alpha > 1e-3)
    if ys.size == 0 or strength <= 0:
        return result
    pad = int(np.ceil(3 * sigma)) + 1
    h, w = alpha.shape
    y0, y1 = max(int(np.min(ys)) - pad, 0), min(int(np.max(ys)) + pad + 1, h)
    x0, x1 = max(int(np.min(xs)) - pad, 0), min(int(np.max(xs)) + pad + 1, w)
    r = result[y0:y1, x0:x1].astype(np.float32)
    t = target[y0:y1, x0:x1].astype(np.float32)
    fine_r = r - cv2.GaussianBlur(r, (0, 0), sigma)
    fine_t = t - cv2.GaussianBlur(t, (0, 0), sigma)
    a = (alpha[y0:y1, x0:x1] * float(strength))[..., None]
    out = result.copy()
    out[y0:y1, x0:x1] = np.clip(r + a * (fine_t - fine_r) + 0.5, 0, 255).astype(np.uint8)
    return out
