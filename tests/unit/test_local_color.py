"""Local (low-frequency) colour transfer and the restoration tone lock."""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.processing.colors import lock_tone, match_color_local


def _lab(img):
    return cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _low(img, s=8.0):
    return cv2.GaussianBlur(_lab(img), (0, 0), s)


def _skin(size=128, base=(200, 150, 130), gradient=0.0):
    x = np.linspace(-1.0, 1.0, size)[None, :, None]
    img = np.array(base, np.float32)[None, None, :] * (1.0 + gradient * x)
    return np.clip(np.repeat(img, size, axis=0), 0, 255).astype(np.uint8)


def _texture(size=128, amp=12.0):
    yy, xx = np.mgrid[0:size, 0:size]
    return (amp * np.sin(xx / 1.5) * np.cos(yy / 1.7))[..., None].astype(np.float32)


def test_follows_target_lighting_and_keeps_swap_detail():
    target = _skin(gradient=0.35)  # one-sided light on the target
    swapped = np.clip(_skin(base=(235, 190, 165)).astype(np.float32) + _texture(), 0, 255).astype(
        np.uint8
    )
    w = np.ones(target.shape[:2], np.float32)
    out, info = match_color_local(swapped, target, w, w)
    inner = (slice(20, 108), slice(20, 108))
    err_before = np.abs(_low(swapped) - _low(target))[inner].mean()
    err_after = np.abs(_low(out) - _low(target))[inner].mean()
    assert err_after < 0.25 * err_before
    detail_in = _lab(swapped)[..., 0] - cv2.GaussianBlur(_lab(swapped)[..., 0], (0, 0), 3)
    detail_out = _lab(out)[..., 0] - cv2.GaussianBlur(_lab(out)[..., 0], (0, 0), 3)
    assert np.corrcoef(detail_in[inner].ravel(), detail_out[inner].ravel())[0, 1] > 0.9
    assert info["mode"] == [1.0]


def test_zero_weight_regions_do_not_tint_the_face():
    target = _skin()
    target[90:120, 40:90] = (60, 45, 40)  # dark beard patch on the target
    swapped = _skin(base=(210, 160, 140))
    w_t = np.ones(target.shape[:2], np.float32)
    w_t[90:120, 40:90] = 0.0  # excluded from the target's skin samples
    w_s = np.ones(target.shape[:2], np.float32)
    out, _ = match_color_local(swapped, target, w_s, w_t)
    beard_area = _lab(out)[95:115, 50:80, 0].mean()
    clean_area = _lab(out)[30:60, 50:80, 0].mean()
    assert abs(beard_area - clean_area) < 2.0  # no dark stain where the beard was


def test_lock_tone_keeps_detail_but_restores_colour():
    reference = _skin(gradient=0.2)
    processed = np.clip(
        reference.astype(np.float32) * np.array([0.85, 0.95, 1.1]) + _texture(), 0, 255
    ).astype(np.uint8)
    out = lock_tone(processed, reference, sigma=4.0)
    inner = (slice(16, 112), slice(16, 112))
    assert np.abs(_low(out) - _low(reference))[inner].mean() < 1.0
    detail_p = _lab(processed)[..., 0] - cv2.GaussianBlur(_lab(processed)[..., 0], (0, 0), 2)
    detail_o = _lab(out)[..., 0] - cv2.GaussianBlur(_lab(out)[..., 0], (0, 0), 2)
    assert np.corrcoef(detail_p[inner].ravel(), detail_o[inner].ravel())[0, 1] > 0.9
