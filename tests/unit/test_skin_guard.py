"""Skin edge guard and outward morph gate (synthetic images, no model weights)."""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.analysis.landmarks import JAW_CONTOUR_106
from localfaceswap.processing.skin import SkinModel, guard_mask, outward_gate, skin_sample_mask
from tests.unit.test_face_shape import _face_points

SKIN = (224, 172, 150)
HAIR = (40, 28, 22)


def _scene(size=256, cx=128.0, cy=118.0, r=60.0, hair_left=True):
    """Skin face + skin neck below; dark hair on the left side (and above the brows)."""
    rng = np.random.default_rng(0)
    img = np.empty((size, size, 3), np.uint8)
    img[:] = SKIN
    if hair_left:
        img[:, : int(cx - 0.75 * r)] = HAIR
    img[: int(cy - 0.75 * r), :] = HAIR  # hair above the forehead band
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img, _face_points(cx=cx, cy=cy, r=r)


def test_skin_model_separates_skin_from_dark_hair():
    img, pts = _scene()
    model = SkinModel.fit(img, skin_sample_mask(pts, img.shape))
    assert model is not None
    patch_skin = np.full((4, 4, 3), SKIN, np.uint8)
    patch_hair = np.full((4, 4, 3), HAIR, np.uint8)
    assert model.likelihood(patch_skin).min() > 0.9
    assert model.likelihood(patch_hair).max() < 0.05


def test_guard_keeps_core_blocks_hair_and_allows_skin():
    img, pts = _scene()
    mask = np.ones(img.shape[:2], np.float32)  # pretend the mask covers everything
    guarded = guard_mask(mask, img, pts, feather_strength=0.12)
    cy = int(pts[86][1])
    assert guarded[cy, int(pts[86][0])] > 0.99  # face core (nose)
    assert guarded[cy, 5] < 0.05  # hair on the left, outside the contour
    assert (
        guarded[min(img.shape[0] - 3, int(pts[JAW_CONTOUR_106[16]][1]) + 25), 128] > 0.9
    )  # neck skin
    brow_top = int(pts[43:52, 1].min())
    assert guarded[brow_top - 25, 128] < 0.05  # hair over the forehead band


def test_outward_gate_blocks_hair_but_not_skin_or_inward_moves():
    img, pts = _scene()
    gate = outward_gate(img, pts)
    assert gate is not None
    jaw = pts[JAW_CONTOUR_106].astype(np.float64)
    center = jaw.mean(axis=0)
    left = int(np.argmin(jaw[:, 0] + np.abs(jaw[:, 1] - center[1])))  # left cheek point
    chin = len(JAW_CONTOUR_106) // 2
    start = jaw[[left, chin, left]]
    end = start + np.array([[-30.0, 0.0], [0.0, 20.0], [25.0, 0.0]])  # out-hair, out-neck, inward
    factors = gate(start, end)
    assert factors[0] < 0.1 and factors[1] > 0.9 and factors[2] == 1.0


def test_guard_is_neutral_when_everything_is_skin():
    img, pts = _scene(hair_left=False)
    img[:] = SKIN
    mask = cv2.GaussianBlur(np.ones(img.shape[:2], np.float32), (0, 0), 3)
    guarded = guard_mask(mask, img, pts, feather_strength=0.12)
    assert np.allclose(guarded, mask, atol=1e-3)


def test_parsed_skin_blocks_skin_coloured_hair():
    """Colour alone cannot see blond (skin-coloured) hair; the parser cue must block it."""
    img, pts = _scene(hair_left=False)
    img[:] = SKIN  # hair has exactly the skin colour
    mask = np.ones(img.shape[:2], np.float32)
    parsed = np.ones(img.shape[:2], np.float32)
    parsed[:, :40] = 0.0  # parser says "hair" on the far left
    brow_top = int(pts[43:52, 1].min())
    parsed[: brow_top - 20, :] = 0.0  # ... and above the forehead band
    colour_only = guard_mask(mask, img, pts, 0.12)
    with_parser = guard_mask(mask, img, pts, 0.12, parsed)
    cy = int(pts[86][1])
    assert colour_only[cy, 5] > 0.9 and with_parser[cy, 5] < 0.05
    assert colour_only[brow_top - 30, 128] > 0.9 and with_parser[brow_top - 30, 128] < 0.05
    assert with_parser[cy, int(pts[86][0])] > 0.99  # face core untouched


def test_profiles_select_guard_modes():
    from localfaceswap.config import load_config

    assert load_config(env={}).edge_guard == "parsing"
    assert load_config(env={}, profile="fast").edge_guard == "off"
    assert load_config(env={}, edge_guard=False).edge_guard == "off"
    assert load_config(env={}, edge_guard=True).edge_guard == "color"
