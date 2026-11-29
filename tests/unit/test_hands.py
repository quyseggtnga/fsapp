"""Hand landmark geometry and hand silhouette (no model weights needed)."""

import zipfile

import numpy as np
import pytest

import localfaceswap.analysis.hands as H
from localfaceswap.exceptions import ModelLoadError


def test_palm_anchor_layout():
    anchors = H._anchors()
    assert anchors.shape == (2016, 2)
    # stride 8: 24x24 cells x 2 anchors first, then stride 16: 12x12 cells x 6 anchors
    assert np.allclose(anchors[0], [0.5 / 24, 0.5 / 24]) and np.allclose(anchors[1], anchors[0])
    assert np.allclose(anchors[1152], [0.5 / 12, 0.5 / 12])
    assert anchors.min() > 0 and anchors.max() < 1


def test_rotation_points_fingers_up():
    wrist = np.array([100.0, 200.0])
    assert abs(H._rotation(wrist, wrist + [0.0, -50.0])) < 1e-9  # fingers up: no rotation
    assert np.isclose(H._rotation(wrist, wrist + [50.0, 0.0]), np.pi / 2)  # fingers right
    assert np.isclose(abs(H._rotation(wrist, wrist + [0.0, 50.0])), np.pi)  # fingers down


def test_roi_transform_maps_centre_and_rotates():
    centre = np.array([300.0, 200.0])
    m = H._roi_transform(centre, 100.0, np.pi / 2, 224)
    assert np.allclose(m[:, :2] @ centre + m[:, 2], [112, 112])
    # with a 90 degree ROI the hand's "up" direction is image +x
    up_in_image = centre + [50.0, 0.0]
    assert np.allclose(m[:, :2] @ up_in_image + m[:, 2], [112, 0])


def _hand_points(wrist=(200.0, 300.0), scale=40.0):
    """Upright synthetic hand: wrist, thumb chain to the left, four straight fingers up."""
    w = np.array(wrist)
    pts = np.zeros((21, 2))
    pts[0] = w
    for k, i in enumerate((1, 2, 3, 4)):  # thumb
        pts[i] = w + [-0.6 * scale - 0.35 * scale * k, -0.5 * scale - 0.3 * scale * k]
    for f, base in enumerate((5, 9, 13, 17)):
        x = (-0.45 + 0.3 * f) * scale
        for j in range(4):
            pts[base + j] = w + [x, -1.6 * scale - 0.45 * scale * j]
    return pts.astype(np.float32)


def test_hand_mask_covers_fingers_and_palm_only():
    hand = H.Hand(points=_hand_points(), presence=0.99)
    mask = H.hand_mask([hand], (480, 400))
    pts = hand.points
    for i in (0, 4, 8, 12, 16, 20):  # wrist, every fingertip
        x, y = np.round(pts[i]).astype(int)
        assert mask[y, x] == 1
    tip = pts[12] + (pts[12] - pts[11]) / np.linalg.norm(pts[12] - pts[11]) * 0.3 * 12
    assert mask[int(tip[1]), int(tip[0])] == 1  # fingertip pad beyond the tip landmark
    assert mask[20, 20] == 0 and mask[460, 380] == 0  # far away untouched
    gap = (pts[7] + pts[11]) / 2  # between index and middle finger near the DIP joints
    assert mask[int(gap[1]), int(gap[0])] == 1  # neighbouring capsules merge (no face sliver)
    assert H.hand_mask([], (10, 10)).sum() == 0


def test_invalid_bundle_fails_closed(tmp_path):
    bad = tmp_path / "hand_landmarker.task"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("something_else.tflite", b"\x00")
    with pytest.raises(ModelLoadError):
        H.HandLandmarker(str(bad))
    (tmp_path / "not_zip.task").write_bytes(b"not a zip")
    with pytest.raises(ModelLoadError):
        H.HandLandmarker(str(tmp_path / "not_zip.task"))
