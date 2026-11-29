"""Face-shape morph: geometry, safety gates and pipeline integration (no model weights)."""

from __future__ import annotations

import numpy as np

from localfaceswap.analysis.landmarks import JAW_CONTOUR_106
from localfaceswap.core.pipeline import StageTimer
from localfaceswap.processing.face_shape import describe_shape, target_contour, warp_contour
from tests.conftest import face_at, synthetic_image
from tests.unit.test_pipeline_fake import FakeLandmarker, fake_106, make_pipeline


def _five(points):
    return points[[38, 88, 86, 52, 61]].astype(np.float32)


def _face_points(cx=300.0, cy=260.0, r=90.0, jaw_scale=1.0, gap=2.0):
    pts = fake_106(cx, cy, r, mouth_gap=gap).astype(np.float64)
    # eye / nose landmarks needed for the canonical frame and yaw proxy
    pts[38], pts[88] = [cx - 0.35 * r, cy - 0.2 * r], [cx + 0.35 * r, cy - 0.2 * r]
    pts[86] = [cx, cy + 0.15 * r]
    jaw = pts[JAW_CONTOUR_106]
    jaw[:, 0] = cx + (jaw[:, 0] - cx) * jaw_scale
    pts[JAW_CONTOUR_106] = jaw
    return pts


def test_identical_shapes_give_no_shift():
    pts = _face_points()
    desired, info = target_contour(pts, _five(pts), describe_shape(pts, _five(pts)), 1.0, 0.12)
    assert np.allclose(desired, pts[JAW_CONTOUR_106], atol=1e-3)
    assert info["max_shift_px"] < 0.01


def test_narrow_source_narrows_target_jaw_and_respects_limits():
    target = _face_points(jaw_scale=1.0)
    source = _face_points(cx=120, cy=140, r=60, jaw_scale=0.8)  # other size/position
    shape = describe_shape(source, _five(source))
    desired, info = target_contour(target, _five(target), shape, 1.0, 0.12)
    n = len(JAW_CONTOUR_106)
    jaw = [n // 4, 3 * n // 4]  # between temples (fixed) and chin
    assert np.ptp(desired[jaw, 0]) < np.ptp(target[JAW_CONTOUR_106][jaw, 0]) - 5
    assert info["width_ratio_source_target"] < 0.95
    # temples (contour ends) are tapered to zero
    assert np.allclose(desired[[0, -1]], target[JAW_CONTOUR_106][[0, -1]], atol=1e-3)
    half, _ = target_contour(target, _five(target), shape, 0.5, 0.12)
    full_shift = np.abs(desired - target[JAW_CONTOUR_106]).max()
    assert np.abs(half - target[JAW_CONTOUR_106]).max() < full_shift
    tiny, _ = target_contour(target, _five(target), shape, 1.0, 0.01)
    assert np.abs(tiny - target[JAW_CONTOUR_106]).max() < full_shift


def test_yaw_and_open_mouth_gates():
    target = _face_points()
    source = _face_points(jaw_scale=0.8)
    turned = source.copy()
    turned[86, 0] += 0.9 * 90  # nose far to one side -> large yaw proxy
    _, info = target_contour(
        target, _five(target), describe_shape(turned, _five(turned)), 1.0, 0.12
    )
    assert info["strength"] == 0.0
    open_mouth = _face_points(jaw_scale=0.8, gap=30.0)
    shape = describe_shape(open_mouth, _five(open_mouth))
    desired, _ = target_contour(target, _five(target), shape, 1.0, 0.12)
    assert np.allclose(desired[:, 1], target[JAW_CONTOUR_106][:, 1], atol=0.5)
    assert np.abs(desired[:, 0] - target[JAW_CONTOUR_106][:, 0]).max() > 2.0


def test_warp_is_identity_without_motion_and_local_with_motion():
    image = synthetic_image(600, 600, seed=3)
    pts = _face_points()
    same, roi = warp_contour(image, pts, pts[JAW_CONTOUR_106])
    assert np.abs(same.astype(int) - image.astype(int)).max() <= 1
    desired = pts[JAW_CONTOUR_106].copy()
    desired[:, 0] = 300 + (desired[:, 0] - 300) * 0.85
    moved, roi = warp_contour(image, pts, desired)
    x0, y0, x1, y1 = roi
    outside = np.ones(image.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(moved[outside], image[outside])
    nose = pts[86].astype(int)  # anchored inner feature barely moves
    patch = (slice(nose[1] - 3, nose[1] + 4), slice(nose[0] - 3, nose[0] + 4))
    assert np.abs(moved[patch].astype(int) - image[patch].astype(int)).mean() < 2.0
    assert np.abs(moved.astype(int) - image.astype(int)).mean() > 0.1


def test_pipeline_applies_morph_and_keeps_output_valid():
    target_pts = _face_points(cx=300, cy=205, r=80)
    source_pts = _face_points(cx=300, cy=205, r=80, jaw_scale=0.8)

    class TwoFaceLandmarker(FakeLandmarker):
        def __init__(self):
            self.calls = 0

        def estimate(self, image, face):
            self.calls += 1
            return (source_pts if image.shape == (300, 300, 3) else target_pts).copy()

    face = face_at(300, 200, 1.2)
    pipe = make_pipeline([face], TwoFaceLandmarker(), face_shape_morph=1.0, color_matching=False)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(300, 300, seed=4), timer)
    assert identity.shape is not None
    target = synthetic_image(400, 600, seed=5)
    res = pipe.swap_target(identity, target, timer)
    info = res.metadata["mask"]["face_shape"]
    assert info["strength"] > 0 and info["width_ratio_source_target"] < 1.0
    assert "face_shape_morph" in timer.timings
    x0, y0, x1, y1 = res.metadata["face_roi"]
    outside = np.ones(target.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(res.image[outside], target[outside])
