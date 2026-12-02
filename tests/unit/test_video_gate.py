"""Video swap gate: per-frame score, fade dynamics, tracker signals, frame preparation."""

import threading
from collections import Counter

import numpy as np
import pytest

from localfaceswap.analysis.landmarks import JAW_CONTOUR_106
from localfaceswap.config import SwapConfig, VideoConfig
from localfaceswap.processing.face_shape import NOSE_TIP_106, yaw_proxy
from localfaceswap.types import DetectedFace
from localfaceswap.video.gate import SwapGate, frame_score
from localfaceswap.video.tracking import TrackUpdate, five_points


def _points(yaw=0.0, cx=200.0, cy=200.0, half=60.0):
    """106 points whose yaw proxy is ``yaw`` (nose between the temples)."""
    pts = np.tile(np.array([cx, cy], np.float32), (106, 1))
    pts += np.random.default_rng(0).uniform(-30, 30, (106, 2)).astype(np.float32)
    pts[JAW_CONTOUR_106[0]] = (cx - half, cy)
    pts[JAW_CONTOUR_106[-1]] = (cx + half, cy)
    pts[NOSE_TIP_106] = (cx + yaw * half, cy)
    return pts


def _score(yaw=0.0, conf=0.9, coast=0, lm_err=0.05, **video):
    return frame_score(_points(yaw), conf, coast, lm_err, SwapConfig(), VideoConfig(**video))


def test_points_helper_yaw():
    assert abs(yaw_proxy(_points(0.5)) - 0.5) < 1e-6


def test_frame_score_factors():
    assert _score().value == 1.0 and _score().reason == "ok"
    # fallback-only detection (threshold 0.6, fallback 0.3): linear ramp
    s = _score(conf=0.45)
    assert s.value == pytest.approx(0.5) and s.reason == "confidence"
    assert _score(conf=0.3).value == 0.0
    # coasting: full strength for gate_coast_frames frames, then 0
    assert _score(coast=2).value == 1.0
    s = _score(coast=3)
    assert s.value == 0.0 and s.reason == "coasting"
    # head yaw: full up to 0.85, 0 from 1.15 (both directions)
    assert _score(yaw=0.8).value == 1.0
    assert _score(yaw=-1.0).value == pytest.approx(0.5) and _score(yaw=1.0).reason == "pose"
    assert _score(yaw=1.2).value == 0.0
    # landmarks disagreeing with the detector
    assert _score(lm_err=0.25).value == pytest.approx(0.5)
    assert _score(lm_err=None).value == 1.0  # tracked frames: not measured
    # the minimum wins
    assert _score(yaw=1.0, conf=0.36).reason == "confidence"


def test_yaw_ramp_must_be_ordered():
    with pytest.raises(ValueError):
        VideoConfig(gate_yaw_start=1.0, gate_yaw_end=0.9)


def test_gate_fades_out_fast_and_in_slowly():
    gate = SwapGate(fade_in_frames=4, fade_out_frames=3)
    gate.reset(1.0)
    assert [round(gate.step(0.0), 3) for _ in range(4)] == [0.667, 0.333, 0.0, 0.0]
    assert [round(gate.step(1.0), 3) for _ in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]
    # partial scores are followed, at most 1/fade_out_frames per frame downwards
    assert gate.step(0.6) == pytest.approx(2 / 3) and gate.step(0.6) == pytest.approx(0.6)
    gate.reset(0.2)
    assert gate.level == pytest.approx(0.2)


class _ScriptedTracker:
    def __init__(self, updates):
        self.updates = list(updates)

    def update(self, rgb, index, force_detect=False):
        return self.updates[index]

    def reset(self, scene_cut=False):
        pass


def _update(yaw=0.0, event="tracked", coast=0, conf=0.9):
    pts = _points(yaw)
    face = DetectedFace(bbox=(140, 140, 260, 260), landmarks=five_points(pts), confidence=conf)
    return TrackUpdate(face, pts, detected=event != "tracked", reacquired=event == "acquired",
                       event=event, coast_age=coast)  # fmt: skip


def _run(updates, **video):
    from localfaceswap.core.pipeline import StageTimer
    from localfaceswap.video.decoder import VideoFrame
    from localfaceswap.video.processing import _prepare_frame, _Temporal

    cfg = VideoConfig(smoothing=False, **video)
    temporal = _Temporal(cfg, 0.08, threading.Event())
    tracker = _ScriptedTracker(updates)
    strengths = []
    for i in range(len(updates)):
        frame = VideoFrame(index=i, rgb=np.zeros((400, 400, 3), np.uint8), pts=i, time_base=None,
                           time_s=i / 25.0, rotation=0)  # fmt: skip
        face, hints = _prepare_frame(frame, tracker, temporal, lambda rgb: False, StageTimer(),
                                     Counter(), [], cfg, SwapConfig())  # fmt: skip
        strengths.append(None if face is None else round(hints.strength, 3))
        temporal.color.finish(i)
    return strengths, temporal.gate_stats


def test_profile_turn_fades_out_skips_and_fades_back_in():
    updates = [_update(event="acquired")] + [_update()] * 2 + [_update(yaw=1.3)] * 4
    updates += [_update(event="redetected")] * 5
    strengths, stats = _run(updates)
    assert strengths[:3] == [1.0, 1.0, 1.0]
    assert strengths[3:7] == [0.667, 0.333, None, None]  # fades out, then not swapped
    assert strengths[7:] == [0.333, 0.667, 1.0, 1.0, 1.0]  # fades back in (3 frames)
    assert stats["skipped"] == 2 and stats["limited_by_pose"] == 4 and stats["faded"] == 4


def test_lost_face_and_long_coasting_fade_out():
    updates = [_update(event="acquired"), _update()]
    updates += [_update(event="coasted", coast=k) for k in (1, 2, 3, 4, 5)]
    strengths, stats = _run(updates)
    assert strengths[:4] == [1.0, 1.0, 1.0, 1.0]  # coast frames 1-2 at full strength
    assert strengths[4:] == [0.667, 0.333, None]
    assert stats["limited_by_coasting"] == 3


def test_gate_off_keeps_full_strength():
    updates = [_update(event="acquired")] + [_update(yaw=1.3, conf=0.31)] * 3
    strengths, stats = _run(updates, swap_gate=False)
    assert strengths == [1.0, 1.0, 1.0, 1.0] and not stats


def test_acquisition_starts_at_the_frame_score():
    strengths, _ = _run([_update(yaw=1.0, event="acquired"), _update(yaw=1.0)])
    assert strengths == [0.5, 0.5]


def test_prepare_frame_fills_the_diagnostics_record():
    from localfaceswap.core.pipeline import StageTimer
    from localfaceswap.video.decoder import VideoFrame
    from localfaceswap.video.processing import _prepare_frame, _Temporal

    cfg = VideoConfig(smoothing=False)
    temporal = _Temporal(cfg, 0.08, threading.Event())
    tracker = _ScriptedTracker([_update(event="acquired"), _update(yaw=1.3)])
    records = []
    for i in range(2):
        frame = VideoFrame(index=i, rgb=np.zeros((400, 400, 3), np.uint8), pts=i, time_base=None,
                           time_s=i / 25.0, rotation=0)  # fmt: skip
        record: dict = {}
        _prepare_frame(frame, tracker, temporal, lambda rgb: False, StageTimer(), Counter(), [],
                       cfg, SwapConfig(), record)  # fmt: skip
        temporal.color.finish(i)
        records.append(record)
    assert records[0]["event"] == "acquired" and records[0]["strength"] == 1.0
    assert records[1]["gate_reason"] == "pose" and records[1]["yaw"] == pytest.approx(1.3, abs=1e-3)
    assert {"confidence", "coast_age", "mouth_ratio", "scene_cut"} <= set(records[0])
    assert not any(isinstance(v, (list, np.ndarray)) for r in records for v in r.values())


def test_a_track_whose_landmarks_disagree_stays_unswapped_between_detections():
    """A "face" found on hair / a hand: bad agreement on the detection frame must also gate
    the tracked frames until the next detection (they used to fade back in)."""

    def upd(event, err):
        u = _update(event=event)
        u.track_landmark_error = err
        if event != "tracked":
            u.landmark_error = err
        return u

    bad = [upd("acquired", 0.6)] + [upd("tracked", 0.6)] * 4 + [upd("redetected", 0.6)]
    strengths, stats = _run(bad + [upd("tracked", 0.6)] * 4)
    assert strengths == [None] * 10 and stats["limited_by_landmarks"] == 10
    good = [upd("acquired", 0.05)] + [upd("tracked", 0.05)] * 4
    strengths, _ = _run(good)
    assert strengths == [1.0] * 5
