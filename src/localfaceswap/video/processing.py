"""Video swap orchestration.

probe -> decode (thread, bounded queue) -> scene cut -> track/associate -> lookahead
(``smoothing_window``: frames wait until the frames after them are tracked) -> centred
landmark smoothing -> swap gate / mouth / occluders -> swap_face (shared image engine;
``video.workers`` threads) -> encode (thread, bounded queue) -> audio mux -> output
validation -> atomic rename.

The source identity is encoded once. Sessions are the FaceSwapper's (no reloads, no
copies). Scene cuts, tracking and temporal smoothing always run in frame order on the
calling thread. With ``workers > 1`` the per-frame ``swap_face`` calls (swap inference,
masks/parsing, colour, blending) run concurrently so the GPU is fed while other frames do
their CPU work; the temporal colour filter is still applied in frame order and frames are
encoded in order, so the output is the same as with one worker. Frames whose target
cannot be tracked or associated are written unchanged.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import threading
import time
import uuid
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from localfaceswap.analysis.landmarks import mouth_open_ratio
from localfaceswap.config import SwapConfig, VideoConfig
from localfaceswap.core.benchmark import PeakRssSampler, latency_stats
from localfaceswap.core.pipeline import FaceHints, StageTimer
from localfaceswap.exceptions import FaceSwapError, OutputWriteError
from localfaceswap.processing.face_shape import yaw_proxy
from localfaceswap.types import DetectedFace
from localfaceswap.video.decoder import VideoFrame, iter_frames, probe_video
from localfaceswap.video.encoder import OUTPUT_EXTENSIONS, VideoEncoder, mux_audio
from localfaceswap.video.gate import MIN_STRENGTH, SwapGate, frame_score
from localfaceswap.video.occlusion import TemporalOcclusion
from localfaceswap.video.temporal import (
    EmaFilter,
    Hysteresis,
    MaskTemporalFilter,
    OneEuroFilter,
    SceneCutDetector,
    smooth_landmarks,
)
from localfaceswap.video.tracking import TargetTracker, TrackUpdate, five_points

if TYPE_CHECKING:
    from localfaceswap.api import FaceSwapper, ImageInput

logger = logging.getLogger(__name__)
_SENTINEL = object()
ProgressCallback = Callable[[int, int | None], None]


@dataclass
class VideoResult:
    output_path: str
    frames: int
    swapped_frames: int
    processing_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _prepare_output(path: str | os.PathLike[str], overwrite: bool) -> Path:
    out = Path(path)
    if out.suffix.lower() not in OUTPUT_EXTENSIONS:
        raise OutputWriteError(f"unsupported video output extension '{out.suffix}'")
    if out.exists() and not overwrite:
        raise OutputWriteError("output file already exists (use overwrite to replace it)")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputWriteError("output directory is not writable") from exc
    return out


class _Pipe:
    """Bounded queue with cooperative cancellation."""

    def __init__(self, size: int, stop: threading.Event) -> None:
        self.q: queue.Queue[Any] = queue.Queue(maxsize=size)
        self.stop = stop

    def put(self, item: Any) -> None:
        while not self.stop.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def get(self) -> Any:
        while True:
            try:
                return self.q.get(timeout=0.1)
            except queue.Empty:
                if self.stop.is_set():
                    return _SENTINEL


class SwapCancelled(Exception):
    """A swap worker stopped waiting because the video job is being cancelled."""


ColorFilter = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class OrderedFilter:
    """Applies a stateful temporal filter (colour EMA, mask filter) in frame order while
    frames are swapped concurrently.

    Frame ``i`` gets its filter from :meth:`for_frame`; calling it blocks until every
    earlier frame has used the filter or been :meth:`finish`-ed (no face, swap error, too
    few pixels for colour statistics). Every frame index must be finished (idempotent).
    Resets requested with :meth:`reset_at` take effect at that frame's turn, exactly as in
    a sequential run.
    """

    def __init__(self, fn: Any, stop: threading.Event) -> None:
        self._fn = fn  # callable with reset()
        self._stop = stop
        self._cond = threading.Condition()
        self._next = 0
        self._finished: set[int] = set()
        self._resets: set[int] = set()

    def reset_at(self, index: int) -> None:
        with self._cond:
            self._resets.add(index)

    def _consume_reset(self, index: int) -> None:
        if index in self._resets:
            self._resets.discard(index)
            self._fn.reset()

    def _advance(self) -> None:
        while self._next in self._finished:
            self._finished.discard(self._next)
            self._consume_reset(self._next)
            self._next += 1
        self._cond.notify_all()

    def finish(self, index: int) -> None:
        with self._cond:
            if index >= self._next:
                self._finished.add(index)
                self._advance()

    def for_frame(self, index: int) -> Callable[..., Any]:
        def apply(*args: Any) -> Any:
            with self._cond:
                while self._next != index:
                    if self._stop.is_set():
                        raise SwapCancelled("video job cancelled")
                    self._cond.wait(timeout=0.1)
                self._consume_reset(index)
                out = self._fn(*args)
                self._next += 1
                self._advance()
            return out

        return apply


OrderedColor = OrderedFilter  # backwards-compatible name


class _Temporal:
    """Per-track temporal state (reset on scene cuts and track re-acquisition).

    Landmarks and mouth state are updated on the calling thread in frame order; the colour
    and mask filters are used from the swap workers, hence :class:`OrderedFilter`.
    """

    def __init__(self, video_cfg: VideoConfig, mouth_on: float, stop: threading.Event) -> None:
        self.cfg = video_cfg
        self.landmarks = OneEuroFilter(video_cfg.smoothing_min_cutoff, video_cfg.smoothing_beta)
        self.color = OrderedFilter(EmaFilter(video_cfg.color_smoothing), stop)
        self.mask = OrderedFilter(MaskTemporalFilter(video_cfg.mask_smoothing), stop)
        self.mouth = Hysteresis(mouth_on, mouth_on * video_cfg.mouth_close_ratio)
        # swap gate: kept across track losses (it fades back in), reset only explicitly
        self.gate = SwapGate(video_cfg.fade_in_frames, video_cfg.fade_out_frames)
        self.gate_stats: Counter[str] = Counter()
        self.occlusion = (
            TemporalOcclusion(
                video_cfg.occlusion_threshold,
                video_cfg.occlusion_warmup,
                video_cfg.occlusion_rate,
                max_frames=video_cfg.occlusion_max_frames,
            )
            if video_cfg.temporal_occlusion
            else None
        )

    def reset(self, index: int) -> None:
        """Reset at frame ``index`` (the colour filter resets at that frame's turn)."""
        self.landmarks.reset()
        self.color.reset_at(index)
        self.mask.reset_at(index)
        self.mouth.reset()
        if self.occlusion is not None:
            self.occlusion.reset()


@dataclass
class _Job:
    frame: VideoFrame
    timer: StageTimer
    face: DetectedFace | None
    hints: FaceHints | None
    prepare_ms: float
    record: dict[str, Any] | None = None  # per-frame diagnostics (video.frame_log)


# (output rgb, swapped?, error code, swap ms)
_Outcome = tuple[np.ndarray, bool, str | None, float]


def swap_video(
    swapper: FaceSwapper,
    source: ImageInput,
    input_video: str | os.PathLike[str],
    output_video: str | os.PathLike[str],
    video_cfg: VideoConfig,
    *,
    overwrite: bool = True,
    progress: ProgressCallback | None = None,
) -> VideoResult:
    started = time.perf_counter()
    cfg = swapper.config
    out_path = _prepare_output(output_video, overwrite)
    info = probe_video(input_video, max_frame_pixels=cfg.max_image_pixels)
    pipeline = swapper.pipeline
    landmarker = swapper.require_landmarker()
    identity = swapper.extract_identity(source)
    tracker = TargetTracker(pipeline.detect, pipeline.encoder.encode, landmarker, cfg, video_cfg)
    stop = threading.Event()
    temporal = _Temporal(video_cfg, cfg.mouth_open_threshold, stop)
    cuts = SceneCutDetector(video_cfg.scene_cut_threshold)

    token = uuid.uuid4().hex[:8]
    # MP4 intermediate keeps DTS for B-frame streams (Matroska may not), any final container.
    tmp_silent = out_path.parent / f".lfs-tmp-{token}-video.mp4"
    tmp_final = out_path.parent / f".lfs-tmp-{token}-final{out_path.suffix}"
    frames_in = _Pipe(video_cfg.queue_size, stop)
    frames_out = _Pipe(video_cfg.queue_size, stop)
    errors: list[BaseException] = []
    encoder_box: dict[str, VideoEncoder] = {}

    def decode_worker() -> None:
        try:
            for frame in iter_frames(input_video, max_frames=video_cfg.max_frames):
                if stop.is_set():
                    break
                frames_in.put(frame)
        except BaseException as exc:  # surfaced in the main thread
            errors.append(exc)
            stop.set()
        finally:
            frames_in.put(_SENTINEL)

    def encode_worker() -> None:
        try:
            while True:
                item = frames_out.get()
                if item is _SENTINEL:
                    break
                frame, rgb = item
                if "enc" not in encoder_box:
                    encoder_box["enc"] = VideoEncoder(
                        tmp_silent,
                        width=rgb.shape[1],
                        height=rgb.shape[0],
                        average_rate=info.average_rate,
                        time_base=frame.time_base,
                        crf=video_cfg.crf,
                        preset=video_cfg.preset,
                        threads=video_cfg.encoder_threads,
                    )
                encoder_box["enc"].write(rgb, frame.pts, frame.time_base)
        except BaseException as exc:
            errors.append(exc)
            stop.set()

    events: Counter[str] = Counter()
    frame_errors: Counter[str] = Counter()
    stage_samples: dict[str, list[float]] = {}
    frame_ms: list[float] = []
    similarities: list[float] = []
    processed = swapped = 0
    threads = [
        threading.Thread(target=decode_worker, name="lfs-decode", daemon=True),
        threading.Thread(target=encode_worker, name="lfs-encode", daemon=True),
    ]
    workers = video_cfg.workers
    executor = (
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lfs-swap")
        if workers > 1
        else None
    )
    max_in_flight = 2 * workers  # frames between tracking and encoding (bounded memory)
    pending: deque[tuple[_Job, Future[_Outcome] | _Outcome]] = deque()

    def emit(job: _Job, outcome: _Outcome) -> None:
        nonlocal processed, swapped
        out_rgb, did_swap, error_code, swap_ms = outcome
        if frame_log is not None and job.record is not None:
            job.record.update(swapped=did_swap, error=error_code)
            frame_log.write(json.dumps(job.record) + "\n")
        if error_code is not None:
            frame_errors[error_code] += 1
        swapped += int(did_swap)
        processed += 1
        frame_ms.append(job.prepare_ms + swap_ms)
        for name, ms in job.timer.timings.items():
            stage_samples.setdefault(name, []).append(ms)
        frames_out.put((job.frame, out_rgb))
        if progress is not None:
            progress(processed, info.frames)

    def drain(limit: int) -> None:
        """Emit finished frames in order; wait for the oldest while above ``limit``."""
        while pending:
            job, outcome = pending[0]
            if isinstance(outcome, Future):
                if len(pending) <= limit and not outcome.done():
                    return
                outcome = outcome.result()
            pending.popleft()
            emit(job, outcome)

    lookahead = (
        _Lookahead(video_cfg.smoothing_window, video_cfg.smoothing_shape_window)
        if video_cfg.smoothing and video_cfg.smoothing_window > 0
        else None
    )

    def dispatch(item: _Tracked) -> None:
        """Temporal stage (frame order) and swap submission of one tracked frame."""
        t0 = time.perf_counter()
        frame = item.frame
        face, hints = _finish_frame(
            frame, item.update, item.cut, item.points, temporal, item.timer, video_cfg, cfg,
            item.record,
        )  # fmt: skip
        if item.record is not None:
            item.record["track_segment"] = item.segment  # smoothing never crosses segments
        prepare_ms = item.track_ms + (time.perf_counter() - t0) * 1000.0
        job = _Job(frame, item.timer, face, hints, prepare_ms, item.record)
        outcome: Future[_Outcome] | _Outcome
        if face is None:
            temporal.color.finish(frame.index)
            temporal.mask.finish(frame.index)
            outcome = (frame.rgb, False, None, 0.0)
        elif executor is None:
            outcome = _swap_job(job, pipeline, identity, temporal)
        else:
            outcome = executor.submit(_swap_job, job, pipeline, identity, temporal)
        pending.append((job, outcome))
        drain(max_in_flight)

    frame_log = (
        open(video_cfg.frame_log, "w", encoding="utf-8")  # noqa: SIM115 (closed in finally)
        if video_cfg.frame_log
        else None
    )
    sampler = PeakRssSampler(interval_s=0.1)
    sampler.__enter__()
    for thread in threads:
        thread.start()
    try:
        for frame in _frames(frames_in):
            t0 = time.perf_counter()
            timer = StageTimer()
            record: dict[str, Any] | None = {} if frame_log is not None else None
            update, cut = _track_frame(frame, tracker, cuts, timer, events, similarities, record)
            tracked = _Tracked(frame, timer, update, cut, record,
                               (time.perf_counter() - t0) * 1000.0)  # fmt: skip
            ready = lookahead.push(tracked) if lookahead is not None else [tracked]
            for item in ready:
                dispatch(item)
        for item in lookahead.flush() if lookahead is not None else []:
            dispatch(item)
        drain(0)
        frames_out.put(_SENTINEL)
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        if "enc" not in encoder_box:
            raise OutputWriteError("no frames were decoded from the input video")
        encoder_box["enc"].close()
        audio_streams = mux_audio(tmp_silent, Path(input_video), tmp_final)
        checks = _validate_output(tmp_final, processed, info, audio_streams, video_cfg)
        os.replace(tmp_final, out_path)
    except BaseException:
        stop.set()
        raise
    finally:
        stop.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        sampler.__exit__(None, None, None)
        if frame_log is not None:
            frame_log.close()
        for thread in threads:
            thread.join(timeout=5)
        if "enc" in encoder_box:
            with contextlib.suppress(Exception):
                encoder_box["enc"].close()
        for tmp in (tmp_silent, tmp_final):
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)

    total_ms = round((time.perf_counter() - started) * 1000.0, 3)
    metadata = {
        "input": {
            "width": info.width,
            "height": info.height,
            "average_rate": float(info.average_rate),
            "frames_reported": info.frames,
            "duration_s": info.duration_s,
            "codec": info.codec,
            "audio_streams": info.audio_streams,
            "variable_frame_rate": info.variable_frame_rate,
        },
        "frames": processed,
        "swapped_frames": swapped,
        "passthrough_frames": processed - swapped,
        "events": dict(events),
        "gate": dict(temporal.gate_stats),
        "frame_errors": dict(frame_errors),
        "target_identity_similarity_mean": (
            round(float(np.mean(similarities)), 4) if similarities else None
        ),
        "frame_latency_ms": latency_stats(frame_ms),
        "stage_latency_ms": {k: latency_stats(v) for k, v in sorted(stage_samples.items())},
        "effective_fps": round(processed / (total_ms / 1000.0), 3) if total_ms else None,
        "peak_rss_mb": round(sampler.peak / (1024 * 1024), 1),
        "total_ms": total_ms,
        "output_checks": checks,
        "providers": swapper.providers,
        "models": swapper.models,
        "research_only": swapper.research_only,
        "video_config": video_cfg.model_dump(),
        "config_hash": cfg.config_hash(),
    }
    logger.info(
        "video swap: %d frames, %d swapped, %.2f fps", processed, swapped, metadata["effective_fps"]
    )
    return VideoResult(str(out_path), processed, swapped, total_ms, metadata)


def _frames(pipe: _Pipe) -> Iterator[VideoFrame]:
    while True:
        item = pipe.get()
        if item is _SENTINEL:
            return
        yield item


@dataclass
class _Tracked:
    """A frame whose tracking is done and whose temporal processing is pending."""

    frame: VideoFrame
    timer: StageTimer
    update: TrackUpdate
    cut: bool
    record: dict[str, Any] | None
    track_ms: float
    segment: int | None = None  # continuous track segment (None: no tracked face)
    points: np.ndarray | None = None  # centred-smoothed landmarks (set by _Lookahead)


# Frames held back for the centred smoothing window at most (bounded RAM at high fps).
MAX_LOOKAHEAD_FRAMES = 16


class _Lookahead:
    """Delays tracked frames until their centred smoothing window is complete.

    A frame is released (in order) once a frame more than ``window`` seconds later has
    been tracked, its track segment ended (scene cut, lost/re-acquired face) or the
    stream ended. Only frames of the same segment are smoothed together; past frames keep
    only their time and landmarks.
    """

    def __init__(self, window: float, shape_window: float) -> None:
        self.window = window
        self.shape_window = shape_window
        self._pending: deque[_Tracked] = deque()
        self._history: deque[tuple[int, float, np.ndarray]] = deque()
        self._segment = 0
        self._open = False

    def push(self, item: _Tracked) -> list[_Tracked]:
        update = item.update
        if update.points is None or update.face is None:
            self._open = False
        else:
            if item.cut or update.reacquired or not self._open:
                self._segment += 1
                self._open = True
            item.segment = self._segment
        self._pending.append(item)
        return self._release(final=False)

    def flush(self) -> list[_Tracked]:
        return self._release(final=True)

    def _ready(self, item: _Tracked) -> bool:
        if item.segment is None or len(self._pending) > MAX_LOOKAHEAD_FRAMES:
            return True
        last = self._pending[-1]
        return last.segment != item.segment or last.frame.time_s - item.frame.time_s >= self.window

    def _release(self, final: bool) -> list[_Tracked]:
        out: list[_Tracked] = []
        while self._pending and (final or self._ready(self._pending[0])):
            item = self._pending.popleft()
            if item.segment is not None:
                with item.timer.stage("smoothing"):
                    item.points = self._smooth(item)
            out.append(item)
        return out

    def _smooth(self, item: _Tracked) -> np.ndarray:
        assert item.update.points is not None
        t0, seg = item.frame.time_s, item.segment
        while self._history and (
            self._history[0][0] != seg or t0 - self._history[0][1] > self.window
        ):
            self._history.popleft()
        times = [t for _, t, _ in self._history] + [t0]
        points = [p for _, _, p in self._history] + [item.update.points]
        centre = len(times) - 1
        for later in self._pending:
            if later.segment != seg or later.frame.time_s - t0 > self.window:
                break
            assert later.update.points is not None
            times.append(later.frame.time_s)
            points.append(later.update.points)
        self._history.append((seg, t0, item.update.points))  # type: ignore[arg-type]
        return smooth_landmarks(
            np.array(times), np.array(points), centre, self.window, self.shape_window
        )


def _track_frame(
    frame: VideoFrame,
    tracker: TargetTracker,
    cuts: SceneCutDetector,
    timer: StageTimer,
    events: Counter[str],
    similarities: list[float],
    record: dict[str, Any] | None,
) -> tuple[TrackUpdate, bool]:
    """Frame-order stage 1: scene cut and tracking. Returns (update, scene cut?)."""
    rgb = frame.rgb
    with timer.stage("scene_cut"):
        cut = cuts(rgb)
    continued = None
    if cut:  # same face, same place, same person: a lighting change, not a cut
        with timer.stage("tracking"):
            continued = tracker.continue_through_cut(rgb, frame.index)
        if continued is not None:
            events["scene_cut_ignored"] += 1
            cut = False
    if cut:
        events["scene_cut"] += 1
        tracker.reset(scene_cut=True)
    if continued is not None:
        update = continued
    else:
        with timer.stage("tracking"):
            update = tracker.update(rgb, frame.index, force_detect=cut)
    events[update.event] += 1
    if record is not None:
        record.update(
            frame=frame.index,
            time_s=round(frame.time_s, 4),
            scene_cut=bool(cut),
            scene_id=events["scene_cut"],  # shots so far (0 = the first shot)
            event=update.event,
            confidence=None if update.face is None else round(float(update.face.confidence), 3),
            coast_age=update.coast_age,
            landmark_error=None
            if update.landmark_error is None
            else round(update.landmark_error, 4),
            identity_similarity=None
            if update.identity_similarity is None
            else round(update.identity_similarity, 3),
        )
    if update.identity_similarity is not None:
        similarities.append(update.identity_similarity)
    return update, cut


def _prepare_frame(
    frame: VideoFrame,
    tracker: TargetTracker,
    temporal: _Temporal,
    cuts: SceneCutDetector,
    timer: StageTimer,
    events: Counter[str],
    similarities: list[float],
    video_cfg: VideoConfig,
    swap_cfg: SwapConfig,
    record: dict[str, Any] | None = None,
) -> tuple[DetectedFace | None, FaceHints | None]:
    """Both sequential stages of a frame without lookahead (causal One Euro smoothing).

    ``record`` (optional) receives the frame's diagnostics (numbers and event names only).
    """
    update, cut = _track_frame(frame, tracker, cuts, timer, events, similarities, record)
    return _finish_frame(frame, update, cut, None, temporal, timer, video_cfg, swap_cfg, record)


def _finish_frame(
    frame: VideoFrame,
    update: TrackUpdate,
    cut: bool,
    smoothed: np.ndarray | None,
    temporal: _Temporal,
    timer: StageTimer,
    video_cfg: VideoConfig,
    swap_cfg: SwapConfig,
    record: dict[str, Any] | None = None,
) -> tuple[DetectedFace | None, FaceHints | None]:
    """Frame-order stage 2: temporal state, swap gate, mouth, occluders -> swap inputs.

    ``smoothed``: centred-smoothed landmarks from the lookahead; None = causal One Euro
    filter (``video.smoothing``) or the raw landmarks.
    """
    if cut:
        temporal.reset(frame.index)
    if update.face is None or update.points is None:
        if video_cfg.swap_gate:
            temporal.gate.step(0.0)
        return None, None
    if update.reacquired:
        temporal.reset(frame.index)
    points = update.points
    if smoothed is not None:
        points = smoothed
    elif video_cfg.smoothing:
        scale = float(np.linalg.norm(points[38] - points[88]))
        points = temporal.landmarks(points, frame.time_s, scale)
    face = DetectedFace(
        bbox=update.face.bbox, landmarks=five_points(points), confidence=update.face.confidence
    )
    strength = 1.0
    if video_cfg.swap_gate:
        score = frame_score(
            points,
            face.confidence,
            update.coast_age,
            update.track_landmark_error,
            swap_cfg,
            video_cfg,
        )
        if cut or update.event == "acquired":
            temporal.gate.reset(score.value)  # nothing to fade from
        strength = temporal.gate.step(score.value)
        if record is not None:
            record.update(
                yaw=round(yaw_proxy(points), 3),
                gate_score=round(score.value, 3),
                gate_reason=score.reason,
                strength=round(strength, 3),
            )
        if score.value < 1.0:
            temporal.gate_stats[f"limited_by_{score.reason}"] += 1
        if strength < MIN_STRENGTH:
            temporal.gate_stats["skipped"] += 1
            return None, None
        if strength < 1.0:
            temporal.gate_stats["faded"] += 1
    ratio = mouth_open_ratio(points)
    if record is not None:
        record["mouth_ratio"] = round(ratio, 4)
    occluder = None
    if temporal.occlusion is not None:
        with timer.stage("temporal_occlusion"):
            occluder, share = temporal.occlusion.update(
                frame.rgb, five_points(points), points, learn=strength >= 0.999
            )
        if occluder is not None:
            temporal.gate_stats["occluder_frames"] += 1
        if record is not None:
            record["occluded_skin"] = round(share, 3)
    hints = FaceHints(
        points106=points,
        mouth_open=temporal.mouth(ratio),
        enhance=video_cfg.enhancement,
        reshape=video_cfg.face_shape_morph,
        color_filter=temporal.color.for_frame(frame.index),
        mask_filter=temporal.mask.for_frame(frame.index) if video_cfg.mask_smoothing > 0 else None,
        strength=strength,
        occluder_alpha=occluder,
    )
    return face, hints


def _swap_job(job: _Job, pipeline: Any, identity: Any, temporal: _Temporal) -> _Outcome:
    """Per-frame swap (may run on a worker thread); always releases the frame's colour turn."""
    assert job.face is not None
    started = time.perf_counter()
    try:
        result = pipeline.swap_face(identity, job.frame.rgb, job.face, job.timer, job.hints)
        image, did_swap, error_code = result.image, True, None
    except FaceSwapError as exc:  # keep the original frame, never abort the whole video
        image, did_swap, error_code = job.frame.rgb, False, exc.code
    finally:
        temporal.color.finish(job.frame.index)
        temporal.mask.finish(job.frame.index)
    return image, did_swap, error_code, (time.perf_counter() - started) * 1000.0


def _validate_output(
    path: Path, frames: int, info: Any, audio_streams: int, video_cfg: VideoConfig
) -> dict[str, Any]:
    """Re-open the muxed file: frame count, duration and audio streams must match."""
    out_info = probe_video(path, max_frame_pixels=2**62)
    decoded = sum(1 for _ in iter_frames(path))
    checks: dict[str, Any] = {
        "frames_written": decoded,
        "frames_expected": frames,
        "audio_streams": audio_streams,
        "duration_s": out_info.duration_s,
    }
    if decoded != frames:
        raise OutputWriteError(f"output has {decoded} frames, expected {frames}")
    if audio_streams != info.audio_streams:
        raise OutputWriteError("audio streams were not preserved")
    if video_cfg.max_frames is None and info.duration_s and out_info.duration_s:
        tolerance = 2.0 / float(info.average_rate) + 0.05
        drift = abs(out_info.duration_s - info.duration_s)
        checks["duration_drift_s"] = round(drift, 4)
        if drift > tolerance:
            raise OutputWriteError(f"output duration drifts by {drift:.3f}s from the input")
    return checks
