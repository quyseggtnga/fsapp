"""Source-face cleanup (glasses frames, hair, objects) on a synthetic aligned face."""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.analysis.alignment import arcface_template
from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106
from localfaceswap.analysis.source_prep import CROP, clean_source
from localfaceswap.processing.face_shape import NOSE_TIP_106
from localfaceswap.processing.skin import face_polygon
from localfaceswap.types import DetectedFace

SKIN = (200, 150, 130)
EYE_L, EYE_R = (77, 103), (147, 103)


def _points() -> np.ndarray:
    """106 points in 224 px ArcFace crop coordinates (frontal face)."""
    cx, cy, r = 112.0, 95.0, 88.0
    pts = np.tile(np.array([cx, cy], np.float32), (106, 1))
    for i, idx in enumerate(JAW_CONTOUR_106):
        a = np.pi * (1.0 - i / (len(JAW_CONTOUR_106) - 1))
        pts[idx] = [cx + r * np.cos(a), cy + 0.2 * r + r * np.sin(a)]
    for i, idx in enumerate(EYEBROWS_106):
        pts[idx] = [cx - 0.6 * r + 1.2 * r * i / (len(EYEBROWS_106) - 1), cy - 0.45 * r]
    for centre, group in ((EYE_L, range(33, 43)), (EYE_R, range(87, 97))):
        for k, idx in enumerate(group):
            a = 2 * np.pi * k / 10
            pts[idx] = [centre[0] + 9 * np.cos(a), centre[1] + 4 * np.sin(a)]
    pts[38], pts[88] = EYE_L, EYE_R
    pts[NOSE_TIP_106] = [112.0, 143.0]
    return pts


class LabelParser:
    """Returns fixed labels (the real parser runs BiSeNet on the crop)."""

    def __init__(self, labels: np.ndarray) -> None:
        self._labels = labels

    def labels(self, crop: np.ndarray) -> np.ndarray:
        return self._labels.copy()


def _scene():
    pts = _points()
    rng = np.random.default_rng(0)
    img = np.full((CROP, CROP, 3), SKIN, np.float32) + rng.normal(0, 2.0, (CROP, CROP, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)
    labels = np.zeros((CROP, CROP), np.uint8)
    cv2.fillConvexPoly(labels, face_polygon(pts), 1)
    for centre, cls in ((EYE_L, 4), (EYE_R, 5)):
        cv2.ellipse(img, centre, (9, 4), 0, 0, 360, (60, 40, 35), -1)
        cv2.ellipse(labels, centre, (9, 4), 0, 0, 360, cls, -1)
    face = DetectedFace((0, 0, CROP, CROP), arcface_template(112) * 2.0, 0.99)
    return img, labels, pts, face


def _skin_err(img: np.ndarray, mask: np.ndarray) -> float:
    return float(np.abs(img[mask].astype(np.float32) - np.array(SKIN, np.float32)).mean())


def _eye_mask() -> np.ndarray:
    m = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.ellipse(m, centre, (10, 5), 0, 0, 360, 1, -1)
    return m > 0


def test_clean_source_is_untouched():
    img, labels, pts, face = _scene()
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert prep.occluded_fraction == 0.0 and prep.warnings == []
    assert np.array_equal(prep.crop, img)
    assert prep.contour_reliability == 1.0


def test_glasses_frames_are_removed_and_eyes_kept():
    img, labels, pts, face = _scene()
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(frames, centre, 22, 1, 3)
    cv2.line(frames, (99, 103), (125, 103), 1, 3)
    img[frames > 0] = (25, 25, 25)
    labels[frames > 0] = 6
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert prep.occluded_fraction > 0
    assert "source_eyes_occluded" not in prep.warnings
    assert _skin_err(prep.crop, frames > 0) < 12.0  # frames filled with skin
    eyes = _eye_mask()
    assert np.array_equal(prep.crop[eyes], img[eyes])  # eyes never filled


def test_dark_sunglasses_are_kept_with_a_warning():
    img, labels, pts, face = _scene()
    lenses = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(lenses, centre, 22, 1, -1)
    cv2.line(lenses, (99, 103), (125, 103), 1, 3)
    img[lenses > 0] = (20, 20, 25)
    labels[lenses > 0] = 6
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert "source_eyes_occluded" in prep.warnings
    assert np.array_equal(prep.crop[lenses > 0], img[lenses > 0])


def test_object_is_filled_from_clean_skin_not_from_unlabelled_marks():
    img, labels, pts, face = _scene()
    hand = np.zeros((CROP, CROP), bool)
    hand[140:170, 50:80] = True  # object on the image-left cheek
    img[hand] = (90, 70, 160)
    labels[hand] = 0
    # an unlabelled dark mark exactly where the mirror would sample (image-right cheek)
    img[140:170, 144:174] = (40, 30, 30)
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert prep.occluded_fraction > 0
    assert _skin_err(prep.crop, hand) < 15.0  # neither the object nor the mark remain


def test_hair_along_the_outline_is_left_alone():
    img, labels, pts, face = _scene()
    inside = labels > 0
    rim = inside & ~(
        cv2.erode(inside.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4) > 0
    )
    rim[:100] = False
    img[rim] = (35, 25, 20)
    labels[rim] = 17
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert np.array_equal(prep.crop, img)  # cut away by the target mask anyway
    assert prep.contour_reliability < 1.0  # but the source outline is not trusted


def test_heavy_hair_is_not_filled_but_reported():
    img, labels, pts, face = _scene()
    hair = np.zeros((CROP, CROP), bool)
    hair[60:200, 30:75] = True
    hair &= labels == 1
    img[hair] = (35, 25, 20)
    labels[hair] = 17
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert "source_face_hair_occluded" in prep.warnings
    assert prep.classes["hair_below_brows"] > 0.08
    assert np.array_equal(prep.crop[hair], img[hair])


def test_analyze_only_reports_without_changing_pixels():
    img, labels, pts, face = _scene()
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(frames, centre, 22, 1, 3)
    img[frames > 0] = (25, 25, 25)
    labels[frames > 0] = 6
    prep = clean_source(img, face, pts, LabelParser(labels), fill=False)
    assert prep.occluded_fraction > 0 and prep.classes["glasses"] > 0
    assert not prep.modified
    assert np.array_equal(prep.crop, img)


def test_source_cleanup_modes_and_bool_compatibility():
    from localfaceswap.config import SwapConfig, load_config

    assert SwapConfig(source_cleanup=True).source_cleanup == "fill"
    assert SwapConfig(source_cleanup=False).source_cleanup == "off"
    assert load_config(env={}, profile="balanced").source_cleanup == "analyze"
    assert load_config(env={}, profile="fast").source_cleanup == "off"


def _lens_labels(labels: np.ndarray, radius: int = 24) -> None:
    """The parser labels clear lenses and rims together as glasses."""
    for centre in (EYE_L, EYE_R):
        cv2.circle(labels, centre, radius, 6, -1)
    for centre, cls in ((EYE_L, 4), (EYE_R, 5)):
        cv2.ellipse(labels, centre, (9, 4), 0, 0, 360, cls, -1)


def test_thin_rim_off_the_parser_label_is_traced_and_removed():
    img, labels, pts, face = _scene()
    rims = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(rims, centre, 27, 1, 1)  # 1 px metal rim, 3 px outside the label
    img[rims > 0] = (235, 235, 240)
    _lens_labels(labels)
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert prep.modified
    assert _skin_err(prep.crop, rims > 0) < 15.0
    eyes = _eye_mask()
    assert np.array_equal(prep.crop[eyes], img[eyes])


def test_unlabelled_thick_bridge_between_the_lenses_is_removed():
    img, labels, pts, face = _scene()
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(frames, centre, 22, 1, 3)
    img[frames > 0] = (25, 25, 25)
    _lens_labels(labels, 23)
    bridge = np.zeros((CROP, CROP), bool)
    bridge[98:105, 99:126] = True  # thick dark bridge the parser did not label
    img[bridge] = (25, 25, 25)
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert _skin_err(prep.crop, bridge) < 15.0
    assert _skin_err(prep.crop, frames > 0) < 15.0


def test_clear_lenses_with_thick_dark_rims_are_not_sunglasses():
    img, labels, pts, face = _scene()
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(frames, centre, 21, 1, 6)  # thick dark rim, clear lens inside
    img[frames > 0] = (20, 20, 20)
    _lens_labels(labels)
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert "source_eyes_occluded" not in prep.warnings
    assert prep.modified and _skin_err(prep.crop, frames > 0) < 15.0


def test_tinted_lens_interior_is_kept_only_the_frame_is_filled():
    img, labels, pts, face = _scene()
    lens = np.zeros((CROP, CROP), np.uint8)
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(lens, centre, 20, 1, -1)
        cv2.circle(frames, centre, 22, 1, 3)
    tint = (lens > 0) & ~_eye_mask()
    img[tint] = (img[tint] * np.array([0.75, 0.8, 0.95])).astype(np.uint8)  # brown tint
    img[frames > 0] = (25, 25, 25)
    _lens_labels(labels)
    prep = clean_source(img, face, pts, LabelParser(labels))
    assert _skin_err(prep.crop, frames > 0) < 15.0
    core = cv2.erode(lens, np.ones((3, 3), np.uint8), iterations=6) > 0
    core &= ~(cv2.dilate(_eye_mask().astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6) > 0)
    assert np.abs(prep.crop[core].astype(int) - img[core].astype(int)).mean() < 1.0


def test_fill_follows_the_face_shading_instead_of_flat_skin():
    img, labels, pts, face = _scene()
    # strong vertical shading (e.g. the side of the nose / eye socket) under the frame
    ramp = np.linspace(0.65, 1.15, CROP, dtype=np.float32)[None, :, None]
    shaded = np.clip(img.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
    frames = np.zeros((CROP, CROP), np.uint8)
    for centre in (EYE_L, EYE_R):
        cv2.circle(frames, centre, 22, 1, 3)
    expected = shaded.copy()
    shaded[frames > 0] = (25, 25, 25)
    labels[frames > 0] = 6
    prep = clean_source(shaded, face, pts, LabelParser(labels))
    err = np.abs(prep.crop[frames > 0].astype(np.float32) - expected[frames > 0]).mean()
    assert err < 8.0
