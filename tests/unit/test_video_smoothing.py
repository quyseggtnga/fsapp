"""Centred landmark smoothing and the lookahead buffer (synthetic landmarks, no weights)."""

from __future__ import annotations

import math

import numpy as np

from localfaceswap.analysis.landmarks import mouth_open_ratio
from localfaceswap.config import VideoConfig
from localfaceswap.core.pipeline import StageTimer
from localfaceswap.types import DetectedFace
from localfaceswap.video.decoder import VideoFrame
from localfaceswap.video.processing import MAX_LOOKAHEAD_FRAMES, _Lookahead, _Tracked
from localfaceswap.video.temporal import _rigid_params, smooth_landmarks
from localfaceswap.video.tracking import TrackUpdate, five_points


def _base() -> np.ndarray:
    """Plausible 106-point layout (unit face around the origin)."""
    rng = np.random.default_rng(42)
    pts = rng.uniform(-0.5, 0.5, (106, 2))
    pts[38], pts[88], pts[86] = [-0.35, -0.2], [0.35, -0.2], [0.0, 0.1]  # eyes, nose
    pts[52], pts[61] = [-0.3, 0.45], [0.3, 0.45]  # mouth corners
    for a, b in ((62, 60), (66, 54), (70, 57)):  # inner lips: closed
        pts[a] = pts[b] = [rng.uniform(-0.2, 0.2), 0.45]
    return pts


def _pose(base, x, y, scale, roll, open_mouth=0.0):
    pts = base.copy()
    for a, b in ((62, 60), (66, 54), (70, 57)):
        pts[a, 1] -= open_mouth / 2
        pts[b, 1] += open_mouth / 2
    c, s = math.cos(roll), math.sin(roll)
    rot = scale * np.array([[c, -s], [s, c]])
    return pts @ rot.T + np.array([x, y])


def _smooth_all(times, points, window=0.1, shape=0.034):
    out = []
    for i in range(len(times)):
        sel = np.flatnonzero(np.abs(times - times[i]) <= window + 1e-9)
        out.append(smooth_landmarks(times[sel], points[sel], int(np.flatnonzero(sel == i)[0]),
                                    window, shape))  # fmt: skip
    return np.array(out)


def _centre(points):
    return np.array([_rigid_params(p)[0][:2] for p in points])


def test_still_head_jitter_is_removed():
    rng = np.random.default_rng(0)
    base, fps = _base(), 30.0
    times = np.arange(90) / fps
    truth = _pose(base, 400, 300, 120, 0.05)
    noisy = np.array([truth + rng.normal(0, 0.6, truth.shape) for _ in times])  # ~0.6 px
    smooth = _smooth_all(times, noisy)
    ref = _rigid_params(truth)[0]
    err_raw = np.linalg.norm(_centre(noisy) - ref[:2], axis=1)[5:-5].mean()
    err_out = np.linalg.norm(_centre(smooth) - ref[:2], axis=1)[5:-5].mean()
    assert err_out < 0.6 * err_raw
    step = np.linalg.norm(np.diff(_centre(smooth), axis=0), axis=1)[5:-5].mean()
    assert step < 0.5 * np.linalg.norm(np.diff(_centre(noisy), axis=0), axis=1)[5:-5].mean()


def test_moving_head_has_no_lag_and_keeps_fast_turns():
    base, fps = _base(), 30.0
    times = np.arange(120) / fps
    # constant velocity (300 px/s), then a 2 Hz head shake of 40 px
    linear = np.array([_pose(base, 100 + 300 * t, 300, 120, 0.0) for t in times])
    out = _smooth_all(times, linear)
    assert np.abs(_centre(out) - _centre(linear))[3:-3].max() < 0.05  # no lag at all
    shake = np.array([_pose(base, 400 + 40 * math.sin(4 * math.pi * t), 300, 120, 0.0)
                      for t in times])  # fmt: skip
    out = _smooth_all(times, shake)
    err = np.linalg.norm(_centre(out) - _centre(shake), axis=1)[5:-5]
    assert err.max() < 1.5  # 40 px amplitude: < 4 % undershoot


def test_scale_and_roll_are_reconstructed():
    base = _base()
    times = np.arange(9) / 30.0
    pts = np.array([_pose(base, 300, 200, 80 + 0.5 * i, 0.3 + 0.01 * i) for i in range(9)])
    out = smooth_landmarks(times, pts, 4, 0.15, 0.034)
    assert np.abs(out - pts[4]).max() < 0.2


def test_single_frame_glitch_is_suppressed():
    base = _base()
    times = np.arange(13) / 30.0
    pts = np.array([_pose(base, 300, 200, 100, 0.0) for _ in times])
    pts[6] = _pose(base, 312, 200, 100, 0.0)  # one bad landmark frame (12 px)
    out = smooth_landmarks(times, pts, 6, 0.2, 0.034)
    assert np.abs(_centre([out])[0] - _centre([pts[0]])[0]).max() < 3.0


def test_mouth_keeps_up_with_speech():
    base = _base()
    times = np.arange(30) / 30.0
    opening = np.array([0.15 if 10 <= i < 14 else 0.0 for i in range(30)])  # opens 4 frames
    pts = np.array([_pose(base, 300, 200, 100, 0.0, o) for o in opening])
    out = _smooth_all(times, pts)
    ratios = np.array([mouth_open_ratio(p) for p in out])
    raw = np.array([mouth_open_ratio(p) for p in pts])
    assert ratios[11] > 0.7 * raw[11] and ratios[16] < 0.2 * raw[11]


def test_single_frame_and_zero_window_return_the_raw_points():
    pts = _pose(_base(), 300, 200, 100, 0.0)[None]
    assert np.allclose(smooth_landmarks(np.zeros(1), pts, 0, 0.1, 0.034), pts[0], atol=1e-3)
    two = np.stack([pts[0], pts[0] + 5])
    assert np.allclose(smooth_landmarks(np.arange(2) / 30, two, 1, 0.0, 0.0), two[1], atol=1e-3)


# ------------------------------------------------------------------------- lookahead
def _item(i, points, *, fps=30.0, event="tracked", cut=False):
    frame = VideoFrame(index=i, pts=i, time_base=None, time_s=i / fps,
                       rgb=np.zeros((4, 4, 3), np.uint8), rotation=0)  # fmt: skip
    if points is None:
        update = TrackUpdate(None, None, detected=True, reacquired=False, event="no_face")
    else:
        face = DetectedFace(bbox=(0, 0, 10, 10), landmarks=five_points(points), confidence=0.9)
        update = TrackUpdate(face, points, detected=False, reacquired=event == "acquired",
                             event=event)  # fmt: skip
    return _Tracked(frame, StageTimer(), update, cut, None, 0.0)


def test_lookahead_releases_frames_in_order_after_the_window():
    base = _pose(_base(), 300, 200, 100, 0.0)
    la = _Lookahead(0.1, 0.034)
    released = []
    released += la.push(_item(0, base, event="acquired"))
    for i in range(1, 4):
        released += la.push(_item(i, base))
    assert [r.frame.index for r in released] == [0]  # frame 3 is 0.1 s after frame 0
    released += la.push(_item(4, base))
    assert [r.frame.index for r in released] == [0, 1]
    released += la.flush()
    assert [r.frame.index for r in released] == [0, 1, 2, 3, 4]
    assert all(r.points is not None and r.segment == 1 for r in released)


def test_lookahead_never_smooths_across_segments():
    base = _base()
    a, b = _pose(base, 300, 200, 100, 0.0), _pose(base, 600, 200, 100, 0.0)
    la = _Lookahead(0.1, 0.034)
    out = la.push(_item(0, a, event="acquired")) + la.push(_item(1, a))
    out += la.push(_item(2, None))  # lost face: the segment ends, everything is released
    assert [r.frame.index for r in out] == [0, 1, 2] and out[2].points is None
    out += la.push(_item(3, b, event="acquired")) + la.push(_item(4, b, cut=True))
    out += la.flush()
    assert [r.segment for r in out] == [1, 1, None, 2, 3]
    assert np.allclose(out[1].points, a, atol=1e-3)  # not pulled towards b
    assert np.allclose(out[3].points, b, atol=1e-3)


def test_lookahead_is_bounded_at_high_frame_rates():
    base = _pose(_base(), 300, 200, 100, 0.0)
    la = _Lookahead(0.5, 0.034)
    held = 0
    for i in range(60):
        la.push(_item(i, base, fps=240.0, event="acquired" if i == 0 else "tracked"))
        held = max(held, len(la._pending))
    assert held <= MAX_LOOKAHEAD_FRAMES + 1


def test_video_config_smoothing_window_defaults():
    cfg = VideoConfig()
    assert cfg.smoothing and cfg.smoothing_window == 0.1 and cfg.smoothing_shape_window > 0
