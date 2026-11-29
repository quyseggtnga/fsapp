"""Lip colour matching (synthetic crops, no model weights)."""

import cv2
import numpy as np
import pytest

from localfaceswap.analysis.parsing import GUARD_SKIN_CLASSES, LIP_CLASSES, class_map
from localfaceswap.processing.lip_color import match_lip_color


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _rgb(lab):
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _lips_scene(lip_lab, size=128):
    lab = np.zeros((size, size, 3), np.float32)
    lab[...] = (65.0, 14.0, 18.0)
    lips = np.zeros((size, size), bool)
    lips[85:100, 44:84] = True
    lab[lips] = lip_lab
    return _rgb(lab), lips


def test_lip_colour_moves_towards_target_lips_only():
    swapped, lips_s = _lips_scene((55.0, 18.0, 12.0))  # pale lips
    target, lips_t = _lips_scene((45.0, 40.0, 20.0))  # red lipstick
    out, info = match_lip_color(swapped, target, lips_s, lips_t, 1.0)
    assert info["applied"] is True
    before = np.median(_lab(swapped)[lips_s], 0)
    after = np.median(_lab(out)[lips_s], 0)
    goal = np.median(_lab(target)[lips_t], 0)
    assert abs(after[1] - goal[1]) < 3.0 < abs(before[1] - goal[1])  # a*: lipstick red
    assert abs(after[0] - before[0]) <= 12.0 + 1.0  # bounded lightness change
    assert np.array_equal(out[:60], swapped[:60])  # skin far from the lips untouched


def test_lip_shift_is_bounded():
    swapped, lips_s = _lips_scene((60.0, 5.0, 5.0))
    target, lips_t = _lips_scene((30.0, 70.0, 50.0))
    out, info = match_lip_color(swapped, target, lips_s, lips_t, 1.0)
    shift = np.asarray(info["shift"])
    assert np.all(np.abs(shift) <= np.array([12.0, 20.0, 15.0]) + 1e-6)


@pytest.mark.parametrize("case", ["missing", "disagree", "off"])
def test_lip_match_skips_unreliable_regions(case):
    swapped, lips_s = _lips_scene((55.0, 18.0, 12.0))
    target, lips_t = _lips_scene((45.0, 40.0, 20.0))
    strength = 1.0
    if case == "missing":
        lips_t = np.zeros_like(lips_t)
    elif case == "disagree":
        lips_s = lips_s.copy()
        lips_s[60:100, 20:110] = True  # parser bled the lips over the chin
    else:
        strength = 0.0
    out, info = match_lip_color(swapped, target, lips_s, lips_t, strength)
    assert info["applied"] is False and np.array_equal(out, swapped)


def test_class_map_regions():
    labels = np.zeros((256, 256), np.int64)
    labels[50:200, 50:200] = 1  # skin
    labels[150:170, 100:150] = 12  # upper lip
    lips = class_map(labels, LIP_CLASSES, (128, 128), sigma=0)
    assert set(np.unique(lips)) == {0.0, 1.0} and lips[80, 62] == 1.0
    skin = class_map(labels, GUARD_SKIN_CLASSES, (128, 128))
    assert skin[60, 40] > 0.99 and skin[80, 62] < 0.5 and 0.0 <= skin.min() <= skin.max() <= 1.0
