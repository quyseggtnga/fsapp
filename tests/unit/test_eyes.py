"""Eye contour fitting (synthetic landmarks and image)."""

import cv2
import numpy as np

from localfaceswap.analysis.landmarks import EYEBROWS_106
from localfaceswap.processing.eyes import EYE_LEFT_106, EYE_RIGHT_106, eye_aspect, fit_eye_contours


def _points(open_ratio):
    pts = np.zeros((106, 2), np.float64)
    for idx, cx in ((EYE_LEFT_106, 140.0), (EYE_RIGHT_106, 260.0)):
        a = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
        pts[idx] = np.stack([cx + 30 * np.cos(a), 200 + 30 * open_ratio * np.sin(a)], axis=1)
    for k, i in enumerate(EYEBROWS_106):
        pts[i] = [100 + 200 * k / (len(EYEBROWS_106) - 1), 140]
    return pts


def _image(points):
    img = np.full((400, 400, 3), 200, np.uint8)
    for idx in (EYE_LEFT_106, EYE_RIGHT_106):
        cv2.fillPoly(img, [np.round(points[idx]).astype(np.int32)], (20, 20, 20))
    return img


def _dark_height(img, x):
    col = img[:, x, 0] < 100
    return int(col.sum())


def test_a_squinting_result_eye_opens_towards_the_target():
    squint, target = _points(0.25), _points(0.6)
    img = _image(squint)
    out, roi, info = fit_eye_contours(img, squint, target, 1.0)
    assert roi is not None
    assert _dark_height(out, 140) > _dark_height(img, 140) + 5  # the left eye opened
    assert info["left"]["aspect_before"] < info["left"]["aspect_target"]
    assert np.array_equal(out[:60], img[:60])  # far from the eyes: untouched


def test_same_eyes_or_zero_strength_change_nothing():
    pts = _points(0.4)
    img = _image(pts)
    out, roi, _ = fit_eye_contours(img, pts, pts, 1.0)
    assert roi is None and out is img
    out, roi, _ = fit_eye_contours(img, _points(0.25), _points(0.6), 0.0)
    assert roi is None


def test_eye_aspect():
    assert abs(eye_aspect(_points(0.5), EYE_LEFT_106) - 0.5 * 0.951) < 0.01  # 10 samples
