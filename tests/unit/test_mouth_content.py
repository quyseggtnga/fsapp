"""Mouth content kept from the target (tongue out, objects, inner mouth) - synthetic labels."""

import numpy as np

from localfaceswap.processing.mouth import mouth_keep_mask

SIZE = 128


def _points(cx=64.0, cy=90.0, half=18.0, gap=2.0):
    """106 points; only the mouth group (52-71) matters: an ellipse of lips."""
    pts = np.zeros((106, 2), np.float32)
    for k, idx in enumerate(range(52, 72)):
        a = 2 * np.pi * k / 20
        pts[idx] = [cx + half * np.cos(a), cy + (6.0 + gap) * np.sin(a)]
    return pts


def _labels(tongue=False, inner=False, huge=False):
    """Parser labels at 256 px (the pipeline resizes them to the crop)."""
    lab = np.ones((256, 256), np.int64)  # skin
    yy, xx = np.mgrid[0:256, 0:256]
    lips = ((xx - 128) / 36.0) ** 2 + ((yy - 180) / 12.0) ** 2 <= 1.0
    lab[lips] = 13
    lab[lips & (yy < 180)] = 12
    if inner:
        lab[((xx - 128) / 24.0) ** 2 + ((yy - 180) / 3.0) ** 2 <= 1.0] = 11
    if tongue:  # sticks out below the lower lip, labelled lower lip
        lab[((xx - 135) / 20.0) ** 2 + ((yy - 205) / 16.0) ** 2 <= 1.0] = 13
    if huge:
        lab[120:250, 40:220] = 13
    return lab


def test_plain_lips_keep_nothing():
    keep, fill, info = mouth_keep_mask(_labels(), _points(), SIZE)
    assert keep is None and fill is None and info["protruding_px"] == 0.0


def test_tongue_sticking_out_is_kept():
    keep, fill, info = mouth_keep_mask(_labels(tongue=True), _points(), SIZE)
    assert keep is not None and info["protruding_px"] > 0
    assert fill is not None and fill[106, 68]  # filled before the swap
    assert keep[106, 68] > 0.9  # tongue below the lips (crop coordinates)
    assert keep[90, 64] > 0.9 and info["whole_mouth"] == 1.0  # the whole mouth is kept
    assert keep[20, 20] == 0.0


def test_inner_mouth_inside_the_lips_is_kept():
    keep, fill, info = mouth_keep_mask(_labels(inner=True), _points(), SIZE)
    assert keep is not None and info["inner_mouth_px"] > 0
    assert fill is None  # the inner mouth is only pasted back, not filled
    assert keep[90, 64] > 0.9


def test_implausibly_large_protrusion_is_skipped():
    keep, fill, info = mouth_keep_mask(_labels(huge=True), _points(), SIZE)
    assert keep is None and fill is None and info.get("skipped") == 1.0


def test_a_thin_rim_along_the_lips_is_the_lip_not_a_protrusion():
    lab = _labels()
    yy, xx = np.mgrid[0:256, 0:256]
    rim = (((xx - 128) / 40.0) ** 2 + ((yy - 182) / 17.0) ** 2 <= 1.0) & (yy > 182)
    lab[rim] = 13  # thick lower lip beyond the landmark lips
    keep, fill, info = mouth_keep_mask(lab, _points(), SIZE)
    assert fill is None and info["protruding_px"] == 0.0


def test_a_sliver_of_inner_mouth_is_left_to_the_swap():
    lab = _labels()
    lab[179:181, 120:136] = 11  # teeth barely showing (tiny vs the lips)
    keep, fill, info = mouth_keep_mask(lab, _points(), SIZE)
    assert keep is None and info["inner_mouth_px"] == 0.0
