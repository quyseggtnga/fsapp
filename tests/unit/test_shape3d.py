"""3D face-shape transfer geometry (synthetic meshes, no model weights)."""

import numpy as np

from localfaceswap.processing.face_shape import warp_points
from localfaceswap.processing.shape3d import (
    EXPRESSION,
    FACE_OVAL,
    shape_transfer,
    umeyama,
    visible_vertices,
)


def _mesh(seed=0, width=1.0):
    """A head-like point cloud: an ellipsoid surface facing the camera (-z = closer)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.2, 1.2, 478)
    v = rng.uniform(-1.0, 1.0, 478)
    x = 80 * width * np.sin(u)
    y = 100 * v
    z = -60 * np.cos(u) * np.sqrt(np.clip(1 - 0.5 * v * v, 0, 1))
    pts = np.column_stack([x, y, z]) + [300.0, 300.0, 0.0]
    pts[468] = [270.0, 270.0, -60.0]  # iris centres (inter-ocular distance 60 px)
    pts[473] = [330.0, 270.0, -60.0]
    return pts


def _rot(yaw_deg):
    a = np.radians(yaw_deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def test_umeyama_recovers_a_similarity():
    a = _mesh()
    r = _rot(25)
    b = 1.3 * (r @ a.T).T + np.array([5.0, -7.0, 3.0])
    s, rot, t = umeyama(a, b)
    assert abs(s - 1.3) < 1e-6 and np.allclose(rot, r, atol=1e-6)
    assert np.allclose((s * (rot @ a.T)).T + t, b, atol=1e-4)


def test_same_shape_in_another_pose_moves_nothing():
    src = _mesh()
    centre = src.mean(axis=0)
    tgt = 0.8 * ((_rot(30) @ (src - centre).T).T) + centre  # same face, turned and smaller
    cur, des, fixed, info = shape_transfer(src, tgt, strength=1.0, max_shift=0.2)
    assert np.abs(des - cur).max() < 1e-6 and info["shape_distance_iod"] < 1e-6
    assert len(fixed) > 0


def test_a_wider_source_face_widens_the_visible_target():
    tgt = _mesh(width=1.0)
    src = _mesh(width=1.15)  # wider cheeks/jaw
    cur, des, fixed, info = shape_transfer(src, tgt, strength=1.0, max_shift=0.2)
    out = (np.abs(des[:, 0] - 300) - np.abs(cur[:, 0] - 300))[np.abs(cur[:, 0] - 300) > 40]
    assert out.mean() > 1.0  # points away from the centre move further out
    assert info["max_shift_px"] <= 0.2 * 200 + 1e-6  # clamped to max_shift x face size
    # expression vertices are fixed points, never moved
    expr = tgt[EXPRESSION, :2]
    assert not np.any(np.all(np.isclose(cur[:, None, :], expr[None]), axis=-1))


def test_hidden_vertices_are_detected():
    mesh = np.zeros((4, 3))
    mesh[0] = [150, 150, 0]  # visible
    mesh[1] = [101, 100, -50]  # in front of vertex 2
    mesh[2] = [101, 101, 40]  # hidden behind vertex 1
    mesh[3] = [200, 200, 30]  # far away: visible
    vis = visible_vertices(mesh, iod=60.0)
    assert vis.tolist() == [True, True, False, True]


def test_warp_points_moves_points_and_keeps_far_pixels():
    img = np.zeros((300, 300, 3), np.uint8)
    img[140:160, 100:120] = 255  # a white patch at x 100..120
    cur = np.array([[110.0, 150.0]])
    des = np.array([[125.0, 150.0]])
    fixed = np.array([[200.0, 150.0], [150.0, 100.0], [150.0, 200.0]])
    out, roi = warp_points(img, cur, des, fixed, np.vstack([cur, fixed]))
    assert out[150, 125].mean() > 200  # the patch moved right
    assert np.array_equal(out[:5, :5], img[:5, :5])
    assert roi[2] > roi[0] and roi[3] > roi[1]
    assert FACE_OVAL[0] == 10  # topology constants are the MediaPipe ones
