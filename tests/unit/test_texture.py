"""Skin texture transfer (target fine band on skin only)."""

import cv2
import numpy as np

from localfaceswap.processing.texture import transfer_skin_texture


def _fine_var(img, mask, sigma=2.0):
    g = img.astype(np.float32)
    return float((g - cv2.GaussianBlur(g, (0, 0), sigma))[mask].var())


def test_fine_band_comes_from_the_target_on_skin_only():
    rng = np.random.default_rng(0)
    target = np.clip(150 + rng.normal(0, 12, (120, 160, 3)), 0, 255).astype(np.uint8)  # grainy
    result = np.full((120, 160, 3), 150, np.uint8)  # smooth swapped skin
    alpha = np.zeros((120, 160), np.float32)
    alpha[20:100, 20:80] = 1.0  # skin
    out = transfer_skin_texture(result, target, alpha, sigma=2.0, strength=1.0)
    skin, other = alpha > 0.5, np.zeros_like(alpha, bool)
    other[20:100, 110:150] = True
    assert _fine_var(out, skin) > 0.7 * _fine_var(target, skin)  # grain restored
    assert np.array_equal(out[other], result[other])  # not on non-skin pixels
    # low frequencies (colour/lighting) stay the result's
    assert abs(float(out[skin].mean()) - 150.0) < 2.0


def test_no_skin_or_zero_strength_changes_nothing():
    a = np.full((10, 10, 3), 100, np.uint8)
    t = np.full((10, 10, 3), 200, np.uint8)
    assert transfer_skin_texture(a, t, np.zeros((10, 10), np.float32), 2.0, 1.0) is a
    assert transfer_skin_texture(a, t, np.ones((10, 10), np.float32), 2.0, 0.0) is a
