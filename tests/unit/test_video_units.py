"""Video building blocks without model weights (synthetic frames, fake components)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from localfaceswap.config import SwapConfig, VideoConfig, load_video_config
from localfaceswap.exceptions import ConfigError, InvalidVideoError, OutputWriteError
from localfaceswap.types import DetectedFace
from localfaceswap.video.temporal import EmaFilter, Hysteresis, OneEuroFilter, SceneCutDetector
from localfaceswap.video.tracking import FIVE_FROM_106, TargetTracker

av = pytest.importorskip("av")


# ----------------------------------------------------------------------------- temporal
def test_one_euro_reduces_jitter_and_follows_motion():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.5, beta=5.0)
    static = [
        f(np.array([[100.0, 100.0]]) + rng.normal(0, 1.0, (1, 2)), i / 30, 40.0) for i in range(60)
    ]
    jitter_out = np.std(np.concatenate(static[10:]), axis=0).mean()
    assert jitter_out < 0.6  # input std is 1.0
    f.reset()
    moving = [f(np.array([[100.0 + 20 * i, 100.0]]), i / 30, 40.0) for i in range(30)]
    assert abs(moving[-1][0, 0] - (100 + 20 * 29)) < 40  # bounded lag at 600 px/s


def test_one_euro_restarts_on_non_increasing_time():
    f = OneEuroFilter(1.0, 1.0)
    f(np.zeros((1, 2)), 1.0, 10.0)
    out = f(np.ones((1, 2)), 0.5, 10.0)  # time went backwards -> restart, no filtering
    assert np.allclose(out, 1.0)


def test_ema_and_hysteresis():
    ema = EmaFilter(0.5)
    ema(np.ones(3), np.zeros(3))
    ratio, shift = ema(np.full(3, 3.0), np.full(3, 2.0))
    assert np.allclose(ratio, 2.0) and np.allclose(shift, 1.0)
    h = Hysteresis(on=0.1, off=0.05)
    assert [h(v) for v in (0.08, 0.12, 0.07, 0.04, 0.09)] == [False, True, True, False, False]


def test_scene_cut_detector():
    cut = SceneCutDetector(0.6)
    blue = np.zeros((72, 128, 3), np.uint8)
    blue[..., 2] = 200
    red = np.zeros_like(blue)
    red[..., 0] = 200
    assert cut(blue) is False
    assert cut(blue.copy()) is False
    assert cut(red) is True


def test_video_config_yaml_and_validation(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(
        "runtime:\n  provider: cpu\nvideo:\n  detection_interval: 7\n", encoding="utf-8"
    )
    assert load_video_config(path, env={}).detection_interval == 7
    assert load_video_config(path, env={}, detection_interval=2).detection_interval == 2
    with pytest.raises(ConfigError):
        load_video_config(env={}, detection_interval=0)


# ----------------------------------------------------------------------------- IO
def _write(path, frames, *, vfr=False, audio=False):
    from tests.video_utils import write_video

    return write_video(
        path, frames, fps=10, audio_seconds=len(frames) / 10 if audio else None, vfr=vfr
    )


def _frames(n, h=64, w=96):
    return [np.full((h, w, 3), (i * 20) % 255, np.uint8) for i in range(n)]


def test_probe_decode_encode_roundtrip_preserves_vfr_timestamps(tmp_path):
    from localfaceswap.video.decoder import iter_frames, probe_video
    from localfaceswap.video.encoder import VideoEncoder

    src = tmp_path / "in.mp4"
    times = _write(src, _frames(12), vfr=True)
    info = probe_video(src, max_frame_pixels=10**6)
    assert (info.width, info.height, info.audio_streams) == (96, 64, 0)
    enc = VideoEncoder(
        tmp_path / "out.mp4", width=96, height=64, average_rate=info.average_rate,
        time_base=info.time_base, crf=18, preset="ultrafast", threads=1,
    )  # fmt: skip
    for frame in iter_frames(src):
        enc.write(frame.rgb, frame.pts, frame.time_base)
    enc.close()
    out_times = sorted(f.time_s for f in iter_frames(tmp_path / "out.mp4"))
    assert np.allclose(out_times, sorted(times), atol=1e-4)


def test_odd_dimensions_are_kept(tmp_path):
    from localfaceswap.video.decoder import iter_frames
    from localfaceswap.video.encoder import VideoEncoder

    enc = VideoEncoder(
        tmp_path / "odd.mkv", width=95, height=63, average_rate=Fraction(10),
        time_base=Fraction(1, 10), crf=18, preset="ultrafast", threads=1,
    )  # fmt: skip
    for i in range(3):
        enc.write(np.full((63, 95, 3), 50 * i, np.uint8), i, Fraction(1, 10))
    enc.close()
    assert next(iter_frames(tmp_path / "odd.mkv")).rgb.shape == (63, 95, 3)


def test_mux_audio_copies_streams(tmp_path):
    from localfaceswap.video.decoder import probe_video
    from localfaceswap.video.encoder import mux_audio

    src = tmp_path / "in.mp4"
    _write(src, _frames(10), audio=True)
    out = tmp_path / "final.mp4"
    assert mux_audio(src, src, out) == 1
    info = probe_video(out, max_frame_pixels=10**6)
    assert info.audio_streams == 1
    with av.open(str(out)) as c:
        assert "localfaceswap" in c.metadata.get("comment", "")


def test_invalid_inputs(tmp_path):
    from localfaceswap.video.decoder import probe_video

    with pytest.raises(InvalidVideoError):
        probe_video(tmp_path / "missing.mp4", max_frame_pixels=10)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(InvalidVideoError):
        probe_video(bad, max_frame_pixels=10**6)
    good = tmp_path / "good.mp4"
    _write(good, _frames(2))
    with pytest.raises(InvalidVideoError, match="pixels"):
        probe_video(good, max_frame_pixels=100)


def test_prepare_output_rules(tmp_path):
    from localfaceswap.video.processing import _prepare_output

    with pytest.raises(OutputWriteError):
        _prepare_output(tmp_path / "x.gif", overwrite=False)
    existing = tmp_path / "x.mp4"
    existing.write_bytes(b"x")
    with pytest.raises(OutputWriteError, match="exists"):
        _prepare_output(existing, overwrite=False)
    assert _prepare_output(existing, overwrite=True) == existing


# ----------------------------------------------------------------------------- tracker
def _points_at(cx, cy, r=40.0):
    pts = np.tile(np.array([cx, cy], np.float32), (106, 1))
    pts += np.random.default_rng(1).uniform(-r, r, (106, 2)).astype(np.float32)
    five = np.array(
        [
            [cx - 15, cy - 10],
            [cx + 15, cy - 10],
            [cx, cy + 2],
            [cx - 12, cy + 15],
            [cx + 12, cy + 15],
        ]
    )
    pts[FIVE_FROM_106] = five
    return pts


def _face(cx, cy):
    return DetectedFace(bbox=(int(cx - 40), int(cy - 40), int(cx + 40), int(cy + 40)),
                        landmarks=_points_at(cx, cy)[FIVE_FROM_106], confidence=0.9)  # fmt: skip


class FakeWorld:
    """Faces carry an identity vector; detection/embedding/landmarks read from here."""

    def __init__(self):
        self.faces: list[tuple[DetectedFace, np.ndarray]] = []
        self.embed_calls = 0

    def detect(self, rgb):
        return [f for f, _ in self.faces]

    def embed(self, rgb, face):
        self.embed_calls += 1
        for f, ident in self.faces:
            if f.bbox == face.bbox:
                return ident
        raise AssertionError("unknown face")

    def estimate(self, rgb, face):
        cx = (face.bbox[0] + face.bbox[2]) / 2
        cy = (face.bbox[1] + face.bbox[3]) / 2
        best = min(
            self.faces,
            key=lambda t: (
                abs((t[0].bbox[0] + t[0].bbox[2]) / 2 - cx)
                + abs((t[0].bbox[1] + t[0].bbox[3]) / 2 - cy)
            ),
        )
        bx = (best[0].bbox[0] + best[0].bbox[2]) / 2
        by = (best[0].bbox[1] + best[0].bbox[3]) / 2
        return _points_at(bx, by)


def _tracker(world, interval=3):
    return TargetTracker(
        world.detect, world.embed, world, SwapConfig(), VideoConfig(detection_interval=interval)
    )


def test_tracker_acquires_tracks_and_rejects_other_person():
    rgb = np.zeros((300, 400, 3), np.uint8)
    me, other = np.eye(4)[0], np.eye(4)[1]
    world = FakeWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _tracker(world)
    assert tracker.update(rgb, 0).event == "acquired"
    assert tracker.update(rgb, 1).event == "tracked"
    # scene cut to a different person: detection runs, identity does not match -> no swap
    tracker.reset()
    world.faces = [(_face(250, 150), other)]
    update = tracker.update(rgb, 2, force_detect=True)
    assert update.event == "identity_rejected" and update.face is None
    # target comes back: re-acquired by identity, even at a new position
    world.faces = [(_face(100, 120), me), (_face(300, 150), other)]
    update = tracker.update(rgb, 3, force_detect=True)
    assert update.event == "reacquired" and update.reacquired
    assert abs((update.face.bbox[0] + update.face.bbox[2]) / 2 - 100) < 5


def test_tracker_no_face_and_periodic_redetection():
    rgb = np.zeros((300, 400, 3), np.uint8)
    world = FakeWorld()
    tracker = _tracker(world, interval=2)
    assert tracker.update(rgb, 0).event == "no_face"
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    events = [tracker.update(rgb, i).event for i in range(1, 6)]
    assert events == ["acquired", "tracked", "redetected", "tracked", "redetected"]


def test_confident_redetection_skips_identity_check():
    rgb = np.zeros((300, 400, 3), np.uint8)
    world = FakeWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _tracker(world, interval=2)
    tracker.update(rgb, 0)  # acquired: 1 embedding (reference)
    calls = world.embed_calls
    for i in range(1, 7):
        tracker.update(rgb, i)
    assert world.embed_calls == calls  # lone, overlapping face: no re-verification


def test_crossing_faces_are_verified_and_rejected_faces_cached():
    rgb = np.zeros((300, 400, 3), np.uint8)
    me, other = np.eye(4)[0], np.eye(4)[1]
    world = FakeWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _tracker(world, interval=3)
    tracker.update(rgb, 0)
    # another person overlaps the predicted box -> identity check is required
    world.faces = [(_face(150, 150), me), (_face(190, 150), other)]
    before = world.embed_calls
    assert tracker.update(rgb, 3).event == "redetected"
    assert world.embed_calls > before
    # only the other person remains: rejected once, then cached until the next interval
    tracker.reset(scene_cut=True)
    world.faces = [(_face(250, 150), other)]
    assert tracker.update(rgb, 4, force_detect=True).event == "identity_rejected"
    calls = world.embed_calls
    for i in (5, 6):
        assert tracker.update(rgb, i).event == "identity_rejected"
    assert world.embed_calls == calls
    assert tracker.update(rgb, 7).event == "identity_rejected"  # interval elapsed: re-check
    assert world.embed_calls == calls + 1


@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".mov"])
def test_bframe_stream_mux_keeps_all_frames(tmp_path, ext):
    """Regression: Matroska B-frame packets without DTS were dropped -> 0 frames."""
    from localfaceswap.video.decoder import iter_frames, probe_video
    from localfaceswap.video.encoder import VideoEncoder, mux_audio

    rng = np.random.default_rng(0)
    frames = [
        np.clip(rng.normal(120, 40, (64, 96, 3)) + i * 3, 0, 255).astype(np.uint8)
        for i in range(16)
    ]
    src = tmp_path / "src.mp4"
    _write(src, frames, vfr=True, audio=True)
    info = probe_video(src, max_frame_pixels=10**6)
    silent = tmp_path / "silent.mkv"  # Matroska intermediate: first packets have no DTS
    enc = VideoEncoder(
        silent, width=96, height=64, average_rate=info.average_rate, time_base=info.time_base,
        crf=18, preset="medium", threads=2,
    )  # fmt: skip
    for frame in iter_frames(src):
        enc.write(frame.rgb, frame.pts, frame.time_base)
    enc.close()
    final = tmp_path / f"final{ext}"
    assert mux_audio(silent, src, final) == 1
    assert sum(1 for _ in iter_frames(final)) == 16


# ------------------------------------------------------------------- ordered colour filter
def _color_run(n, no_face, no_color, resets, workers, seed):
    """Drive OrderedColor like swap_video: frames are prepared and submitted in order
    (no-face frames are finished right away), workers take random times, some swaps
    finish without using the filter (errors / too few pixels)."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from localfaceswap.video.processing import OrderedColor
    from localfaceswap.video.temporal import EmaFilter

    rng = np.random.default_rng(seed)
    delays = rng.random(n) * 0.003
    stop = threading.Event()
    color = OrderedColor(EmaFilter(0.8), stop)
    results = {}

    def swap(i, color_filter):
        try:
            time.sleep(delays[i])
            if i not in no_color:
                results[i] = color_filter(np.full(3, float(i)), np.full(3, -float(i)))
        finally:
            color.finish(i)

    futures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for i in range(n):
                if i in resets:
                    color.reset_at(i)
                if i in no_face:
                    color.finish(i)
                else:
                    futures.append(pool.submit(swap, i, color.for_frame(i)))
            for f in futures:
                f.result(timeout=10)
        finally:
            stop.set()  # never leave workers blocked if an assertion fails
    return results


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_ordered_color_matches_the_sequential_filter(workers):
    from localfaceswap.video.temporal import EmaFilter

    n, no_face, no_color, resets = 40, {3, 4, 17, 39}, {8, 9, 21}, {4, 12, 21, 25}
    ema, expected = EmaFilter(0.8), {}
    for i in range(n):  # sequential reference (swap_video with one worker)
        if i in resets:
            ema.reset()
        if i not in no_face and i not in no_color:
            expected[i] = ema(np.full(3, float(i)), np.full(3, -float(i)))
    for seed in range(3):
        got = _color_run(n, no_face, no_color, resets, workers, seed)
        assert set(got) == set(expected)
        for i, (ratio, shift) in expected.items():
            assert np.allclose(got[i][0], ratio) and np.allclose(got[i][1], shift)


def test_ordered_color_waiters_stop_on_cancellation():
    import threading

    from localfaceswap.video.processing import OrderedColor, SwapCancelled
    from localfaceswap.video.temporal import EmaFilter

    stop = threading.Event()
    color = OrderedColor(EmaFilter(0.5), stop)
    errors = []

    def late_frame() -> None:
        try:
            color.for_frame(5)(np.ones(3), np.zeros(3))  # frames 0-4 never finish
        except SwapCancelled as exc:
            errors.append(exc)

    t = threading.Thread(target=late_frame)
    t.start()
    stop.set()
    t.join(timeout=5)
    assert not t.is_alive() and len(errors) == 1


def test_video_config_workers_bounds():
    assert VideoConfig().workers == 1
    assert VideoConfig(workers=4).workers == 4
    with pytest.raises(ValueError):
        VideoConfig(workers=0)


# ------------------------------------------------------------------- occlusion robustness
class OccludedWorld(FakeWorld):
    """``hidden`` faces are missed by the detector (e.g. a hand over them) but their
    landmarks can still be followed from the previous position."""

    def __init__(self):
        super().__init__()
        self.hidden = False

    def detect(self, rgb):
        return [] if self.hidden else super().detect(rgb)


def _occl_tracker(world, interval=2, coast=4, reacquire=6):
    cfg = VideoConfig(detection_interval=interval, coast_frames=coast, reacquire_frames=reacquire)
    return TargetTracker(world.detect, world.embed, world, SwapConfig(), cfg)


def test_tracked_face_missed_by_the_detector_is_coasted_for_a_while():
    rgb = np.zeros((300, 400, 3), np.uint8)
    world = OccludedWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _occl_tracker(world, interval=2, coast=4)
    assert tracker.update(rgb, 0).event == "acquired"
    world.hidden = True  # hand over the face from frame 1
    events = [tracker.update(rgb, i).event for i in range(1, 9)]
    # detections at 2, 4, 6 miss; landmarks keep the track until the coast window (4) ends
    assert events[:5] == ["tracked", "coasted", "tracked", "coasted", "tracked"]
    assert "no_face" in events[5:]
    world.hidden = False
    assert tracker.update(rgb, 9, force_detect=True).event in {
        "reacquired_by_position",
        "redetected",
    }


def test_lost_face_is_reacquired_by_position_without_identity_check():
    rgb = np.zeros((300, 400, 3), np.uint8)
    me, other = np.eye(4)[0], np.eye(4)[1]
    world = OccludedWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _occl_tracker(world, coast=0, reacquire=6)
    tracker.update(rgb, 0)
    world.hidden = True
    assert tracker.update(rgb, 2).event == "no_face"  # coasting off: track dropped
    world.hidden = False
    # the occluded target embeds like someone else now, but it is the only face there
    world.faces = [(_face(152, 150), other)]
    calls = world.embed_calls
    update = tracker.update(rgb, 4)
    assert update.event == "reacquired_by_position" and update.face is not None
    assert world.embed_calls == calls  # no ArcFace check


def test_position_reacquisition_has_limits():
    rgb = np.zeros((300, 400, 3), np.uint8)
    me, other = np.eye(4)[0], np.eye(4)[1]
    # 1) too late: identity check is required again
    world = OccludedWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _occl_tracker(world, coast=0, reacquire=3)
    tracker.update(rgb, 0)
    world.hidden = True
    tracker.update(rgb, 2)
    world.hidden = False
    world.faces = [(_face(150, 150), other)]
    assert tracker.update(rgb, 10).event == "identity_rejected"
    # 2) after an identity rejection the position is not trusted any more
    assert tracker.update(rgb, 11, force_detect=True).event == "identity_rejected"
    # 3) a second face next to the old place makes it ambiguous -> identity check
    world = OccludedWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _occl_tracker(world, coast=0, reacquire=6)
    tracker.update(rgb, 0)
    world.hidden = True
    tracker.update(rgb, 2)
    world.hidden = False
    world.faces = [(_face(150, 150), other), (_face(200, 150), other)]
    assert tracker.update(rgb, 4).event == "identity_rejected"
    # 4) a scene cut forgets the old place
    world = OccludedWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _occl_tracker(world, coast=0, reacquire=6)
    tracker.update(rgb, 0)
    tracker.reset(scene_cut=True)
    world.faces = [(_face(150, 150), other)]
    assert tracker.update(rgb, 1, force_detect=True).event == "identity_rejected"


def test_tracker_reports_coast_age_and_landmark_agreement():
    rgb = np.zeros((300, 400, 3), np.uint8)
    world = OccludedWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _occl_tracker(world, interval=1, coast=4)
    first = tracker.update(rgb, 0)
    assert first.event == "acquired" and first.coast_age == 0
    assert first.landmark_error is not None and first.landmark_error < 1e-6  # same 5 points
    world.hidden = True
    ages = [tracker.update(rgb, i).coast_age for i in range(1, 4)]
    assert ages == [1, 2, 3]


def test_tracked_frames_between_coast_detections_keep_the_coast_age():
    rgb = np.zeros((300, 400, 3), np.uint8)
    world = OccludedWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _occl_tracker(world, interval=2, coast=8)
    tracker.update(rgb, 0)
    world.hidden = True
    updates = [tracker.update(rgb, i) for i in range(1, 7)]
    assert [u.event for u in updates] == ["tracked", "coasted", "tracked", "coasted", "tracked",
                                          "coasted"]  # fmt: skip
    assert [u.coast_age for u in updates] == [0, 1, 2, 3, 4, 5]


def test_scene_cut_candidate_with_the_same_face_is_ignored():
    rgb = np.zeros((300, 400, 3), np.uint8)
    me, other = np.eye(4)[0], np.eye(4)[1]
    world = FakeWorld()
    world.faces = [(_face(150, 150), me)]
    tracker = _tracker(world)
    tracker.update(rgb, 0)
    update = tracker.continue_through_cut(rgb, 1)  # lighting flash: same person, same place
    assert update is not None and update.event == "cut_ignored" and tracker.active
    assert update.identity_similarity == pytest.approx(1.0)
    world.faces = [(_face(150, 150), other)]  # a real cut to another person at that place
    assert tracker.continue_through_cut(rgb, 2) is None
    world.faces = []
    assert tracker.continue_through_cut(rgb, 3) is None


def test_prepare_frame_keeps_temporal_state_through_a_false_cut():
    import threading
    from collections import Counter

    from localfaceswap.core.pipeline import StageTimer
    from localfaceswap.video.decoder import VideoFrame
    from localfaceswap.video.processing import _prepare_frame, _Temporal

    world = FakeWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _tracker(world)
    cfg = VideoConfig(smoothing=False, swap_gate=False)
    temporal = _Temporal(cfg, 0.08, threading.Event())
    events: Counter[str] = Counter()
    cut_at = {2}
    for i in range(4):
        frame = VideoFrame(index=i, rgb=np.zeros((300, 400, 3), np.uint8), pts=i,
                           time_base=None, time_s=i / 25.0, rotation=0)  # fmt: skip
        face, _ = _prepare_frame(frame, tracker, temporal, lambda rgb, i=i: i in cut_at,
                                 StageTimer(), events, [], cfg, SwapConfig())  # fmt: skip
        temporal.color.finish(i)
        assert face is not None
    assert events["scene_cut_ignored"] == 1 and events["scene_cut"] == 0
    assert events["cut_ignored"] == 1


def test_detection_landmark_agreement_is_carried_through_tracked_frames():
    world = FakeWorld()
    world.faces = [(_face(150, 150), np.eye(4)[0])]
    tracker = _tracker(world, interval=3)
    rgb = np.zeros((300, 400, 3), np.uint8)
    updates = [tracker.update(rgb, i) for i in range(4)]
    assert [u.event for u in updates] == ["acquired", "tracked", "tracked", "redetected"]
    assert all(u.track_landmark_error is not None for u in updates)
    assert updates[1].landmark_error is None  # per-frame field: detection frames only
    assert updates[1].track_landmark_error == updates[0].landmark_error
