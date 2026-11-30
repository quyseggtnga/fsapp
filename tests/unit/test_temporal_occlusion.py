"""Temporal occluder detection on synthetic faces (no model weights)."""

import numpy as np
import pytest

from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106
from localfaceswap.video.occlusion import TemporalOcclusion
from localfaceswap.video.tracking import five_points

CX, CY, R = 200.0, 190.0, 110.0


def _points():
    pts = np.tile(np.array([CX, CY], np.float32), (106, 1))
    for i, idx in enumerate(JAW_CONTOUR_106):
        a = np.pi * (1.0 - i / (len(JAW_CONTOUR_106) - 1))
        pts[idx] = [CX + R * np.cos(a), CY + 0.15 * R + R * np.sin(a)]
    for i, idx in enumerate(EYEBROWS_106):
        pts[idx] = [CX - 0.6 * R + 1.2 * R * i / (len(EYEBROWS_106) - 1), CY - 0.45 * R]
    for group, ex in ((range(33, 43), CX - 0.38 * R), (range(87, 97), CX + 0.38 * R)):
        for k, idx in enumerate(group):
            a = 2 * np.pi * k / 10
            pts[idx] = [ex + 0.15 * R * np.cos(a), CY - 0.25 * R + 0.06 * R * np.sin(a)]
    pts[38], pts[88] = [CX - 0.38 * R, CY - 0.25 * R], [CX + 0.38 * R, CY - 0.25 * R]
    pts[86] = [CX, CY + 0.12 * R]
    for k, idx in enumerate(range(52, 72)):
        a = 2 * np.pi * k / 20
        pts[idx] = [CX + 0.3 * R * np.cos(a), CY + 0.5 * R + 0.08 * R * np.sin(a)]
    pts[52], pts[61] = [CX - 0.32 * R, CY + 0.5 * R], [CX + 0.32 * R, CY + 0.5 * R]
    return pts


def _frame(seed, gain=1.0, disc=None):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    img = np.full((400, 400, 3), 90.0, np.float32)
    face = ((xx - CX) / R) ** 2 + ((yy - CY - 10) / (1.25 * R)) ** 2 <= 1.0
    shade = 1.0 - 0.15 * ((xx - CX) / R) ** 2
    img[face] = np.array([205.0, 160.0, 135.0]) * shade[face, None]
    img = img * gain + rng.normal(0, 2.0, img.shape)
    if disc is not None:
        (dx, dy, color) = disc
        m = (xx - dx) ** 2 + (yy - dy) ** 2 <= 22**2
        img[m] = color
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.fixture
def model():
    return TemporalOcclusion(threshold=4.0, warmup=5, rate=0.1)


def _learn(model, n=8):
    pts = _points()
    for i in range(n):
        alpha, share = model.update(_frame(i), five_points(pts), pts)
        assert alpha is None and share == 0.0
    return pts


def test_clean_face_is_never_flagged(model):
    pts = _learn(model)
    for i in range(8, 20):
        alpha, share = model.update(_frame(i), five_points(pts), pts)
        assert alpha is None and share == 0.0


def test_object_over_the_cheek_is_flagged_only_there(model):
    pts = _learn(model)
    cheek = (CX - 0.5 * R, CY + 0.2 * R)
    for color in ((60, 60, 160), (165, 128, 112)):  # a blue cup, a skin-like object (dE ~10)
        alpha, share = model.update(_frame(30, disc=(*cheek, color)), five_points(pts), pts)
        assert alpha is not None and share > 0.0, color
        assert alpha[int(cheek[1]), int(cheek[0])] > 0.9
        assert alpha[int(CY + 0.2 * R), int(CX + 0.5 * R)] < 0.05  # other cheek
        assert alpha[20, 20] == 0.0
    # gone again: no flag, and the object was never learned into the model
    alpha, _ = model.update(_frame(31), five_points(pts), pts)
    assert alpha is None


def test_global_lighting_change_is_not_an_occluder(model):
    pts = _learn(model)
    alpha, share = model.update(_frame(40, gain=0.85), five_points(pts), pts)
    assert alpha is None and share == 0.0


def test_object_over_most_of_the_face_is_kept_then_the_model_restarts(model):
    pts = _learn(model)
    other = _frame(50)
    other[100:330, 80:320] = (40, 120, 60)  # a large object over most of the face
    alpha, share = model.update(other, five_points(pts), pts)
    assert alpha is not None and share > 0.5  # kept from the target, not the visible skin
    assert alpha[int(CY + 0.3 * R), int(CX)] > 0.9
    for _ in range(20):  # it never goes away: the model restarts on the new appearance
        alpha, share = model.update(other, five_points(pts), pts)
    assert alpha is None


def test_uniform_change_of_the_whole_face_is_lighting(model):
    pts = _learn(model)
    alpha, share = model.update(_frame(52, gain=1.1), five_points(pts), pts)
    assert alpha is None and share == 0.0


def test_reset_forgets_the_face(model):
    pts = _learn(model)
    model.reset()
    alpha, share = model.update(_frame(60, disc=(CX - 0.5 * R, CY + 0.2 * R, (60, 60, 160))),
                                five_points(pts), pts)  # fmt: skip
    assert alpha is None and share == 0.0  # first frame after a reset only learns


def _eye_and_mouth_change(img):
    out = img.copy()
    ey, ex = int(CY - 0.25 * R), int(CX - 0.38 * R)
    out[ey - 6 : ey + 6, ex - 14 : ex + 14] = (40, 30, 30)  # dark eye (blink / iris)
    my, mx = int(CY + 0.5 * R), int(CX)
    out[my - 8 : my + 8, mx - 25 : mx + 25] = (70, 20, 30)  # open mouth
    return out


def test_eyes_and_mouth_changing_alone_are_not_occluders(model):
    pts = _learn(model)
    alpha, share = model.update(_eye_and_mouth_change(_frame(70)), five_points(pts), pts)
    assert alpha is None and share == 0.0


def test_an_object_crossing_cheek_and_eye_is_kept_across_the_eye(model):
    pts = _learn(model)
    img = _frame(71)
    ey, ex = int(CY - 0.25 * R), int(CX - 0.38 * R)
    img[ey - 8 : int(CY + 0.45 * R), ex - 10 : ex + 10] = (
        40,
        120,
        60,
    )  # from the eye down the cheek
    alpha, _ = model.update(img, five_points(pts), pts)
    assert alpha is not None
    assert alpha[ey, ex] > 0.9  # the part over the eye is kept too
    assert alpha[int(CY + 0.3 * R), ex] > 0.9


def test_a_persistent_change_is_released_after_max_frames():
    model = TemporalOcclusion(threshold=4.0, warmup=5, rate=0.1, max_frames=10)
    pts = _learn(model)
    cheek = (CX - 0.5 * R, CY + 0.2 * R, (60, 60, 160))  # stays forever (e.g. new shading)
    flagged = []
    for i in range(40):
        alpha, _ = model.update(_frame(80 + i, disc=cheek), five_points(pts), pts)
        flagged.append(alpha is not None)
    assert all(flagged[:10])  # a passing object would still be kept
    assert not any(flagged[-10:])  # a lasting change is learned: the swap comes back
