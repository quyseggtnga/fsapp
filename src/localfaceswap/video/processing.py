"""Video swap orchestration.

probe -> decode (thread, bounded queue) -> scene cut -> track/associate -> smooth ->
swap_face (shared image engine; ``video.workers`` threads) -> encode (thread, bounded
queue) -> audio mux -> output validation -> atomic rename.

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
from localfaceswap.video.temporal import EmaFilter, Hysteresis, OneEuroFilter, SceneCutDetector
from localfaceswap.video.tracking import TargetTracker, five_points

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


class OrderedColor:
    """Applies the stateful temporal colour filter in frame order while frames are swapped
    concurrently.

    Frame ``i`` gets its filter from :meth:`for_frame`; calling it blocks until every
    earlier frame has used the filter or been :meth:`finish`-ed (no face, swap error, too
    few pixels for colour statistics). Every frame index must be finished (idempotent).
    Resets requested with :meth:`reset_at` take effect at that frame's turn, exactly as in
    a sequential run.
    """

    def __init__(self, ema: EmaFilter, stop: threading.Event) -> None:
        self._ema = ema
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
            self._ema.reset()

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

    def for_frame(self, index: int) -> ColorFilter:
        def apply(ratio: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            with self._cond:
                while self._next != index:
                    if self._stop.is_set():
                        raise SwapCancelled("video job cancelled")
                    self._cond.wait(timeout=0.1)
                self._consume_reset(index)
                out = self._ema(ratio, shift)
                self._next += 1
                self._advance()
            return out

        return apply


class _Temporal:
    """Per-track temporal state (reset on scene cuts and track re-acquisition).

    Landmarks and mouth state are updated on the calling thread in frame order; the colour
    filter is used from the swap workers, hence :class:`OrderedColor`.
    """

    def __init__(self, video_cfg: VideoConfig, mouth_on: float, stop: threading.Event) -> None:
        self.cfg = video_cfg
        self.landmarks = OneEuroFilter(video_cfg.smoothing_min_cutoff, video_cfg.smoothing_beta)
        self.color = OrderedColor(EmaFilter(video_cfg.color_smoothing), stop)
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
            face, hints = _prepare_frame(
                frame, tracker, temporal, cuts, timer, events, similarities, video_cfg, cfg,
                record,
            )  # fmt: skip
            job = _Job(frame, timer, face, hints, (time.perf_counter() - t0) * 1000.0, record)
            outcome: Future[_Outcome] | _Outcome
            if face is None:
                temporal.color.finish(frame.index)
                outcome = (frame.rgb, False, None, 0.0)
            elif executor is None:
                outcome = _swap_job(job, pipeline, identity, temporal.color)
            else:
                outcome = executor.submit(_swap_job, job, pipeline, identity, temporal.color)
            pending.append((job, outcome))
            drain(max_in_flight)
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
    """Sequential part of a frame (frame order): scene cut, tracking, temporal smoothing.

    ``record`` (optional) receives the frame's diagnostics (numbers and event names only).
    """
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
        temporal.reset(frame.index)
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
    if update.face is None or update.points is None:
        if video_cfg.swap_gate:
            temporal.gate.step(0.0)
        return None, None
    if update.reacquired:
        temporal.reset(frame.index)
    points = update.points
    if video_cfg.smoothing:
        scale = float(np.linalg.norm(points[38] - points[88]))
        points = temporal.landmarks(points, frame.time_s, scale)
    face = DetectedFace(
        bbox=update.face.bbox, landmarks=five_points(points), confidence=update.face.confidence
    )
    strength = 1.0
    if video_cfg.swap_gate:
        score = frame_score(
            points, face.confidence, update.coast_age, update.landmark_error, swap_cfg, video_cfg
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
        strength=strength,
        occluder_alpha=occluder,
    )
    return face, hints


def _swap_job(job: _Job, pipeline: Any, identity: Any, color: OrderedColor) -> _Outcome:
    """Per-frame swap (may run on a worker thread); always releases the frame's colour turn."""
    assert job.face is not None
    started = time.perf_counter()
    try:
        result = pipeline.swap_face(identity, job.frame.rgb, job.face, job.timer, job.hints)
        image, did_swap, error_code = result.image, True, None
    except FaceSwapError as exc:  # keep the original frame, never abort the whole video
        image, did_swap, error_code = job.frame.rgb, False, exc.code
    finally:
        color.finish(job.frame.index)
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
