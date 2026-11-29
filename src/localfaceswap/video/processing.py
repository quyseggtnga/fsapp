"""Video swap orchestration.

probe -> decode (thread, bounded queue) -> scene cut -> track/associate -> smooth ->
swap_face (shared image engine) -> encode (thread, bounded queue) -> audio mux ->
output validation -> atomic rename.

The source identity is encoded once. Sessions are the FaceSwapper's (no reloads). A
single inference worker processes frames in order; frames whose target cannot be
tracked or associated are written unchanged.
"""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from localfaceswap.analysis.landmarks import mouth_open_ratio
from localfaceswap.config import VideoConfig
from localfaceswap.core.benchmark import PeakRssSampler, latency_stats
from localfaceswap.core.pipeline import FaceHints, StageTimer
from localfaceswap.exceptions import FaceSwapError, OutputWriteError
from localfaceswap.types import DetectedFace
from localfaceswap.video.decoder import VideoFrame, iter_frames, probe_video
from localfaceswap.video.encoder import OUTPUT_EXTENSIONS, VideoEncoder, mux_audio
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


class _Temporal:
    """Per-track temporal state (reset on scene cuts and track re-acquisition)."""

    def __init__(self, video_cfg: VideoConfig, mouth_on: float) -> None:
        self.cfg = video_cfg
        self.landmarks = OneEuroFilter(video_cfg.smoothing_min_cutoff, video_cfg.smoothing_beta)
        self.color = EmaFilter(video_cfg.color_smoothing)
        self.mouth = Hysteresis(mouth_on, mouth_on * video_cfg.mouth_close_ratio)

    def reset(self) -> None:
        self.landmarks.reset()
        self.color.reset()
        self.mouth.reset()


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
    temporal = _Temporal(video_cfg, cfg.mouth_open_threshold)
    cuts = SceneCutDetector(video_cfg.scene_cut_threshold)

    token = uuid.uuid4().hex[:8]
    # MP4 intermediate keeps DTS for B-frame streams (Matroska may not), any final container.
    tmp_silent = out_path.parent / f".lfs-tmp-{token}-video.mp4"
    tmp_final = out_path.parent / f".lfs-tmp-{token}-final{out_path.suffix}"
    stop = threading.Event()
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
    sampler = PeakRssSampler(interval_s=0.1)
    sampler.__enter__()
    for thread in threads:
        thread.start()
    try:
        for frame in _frames(frames_in):
            t0 = time.perf_counter()
            timer = StageTimer()
            out_rgb, did_swap = _process_frame(
                frame, pipeline, identity, tracker, temporal, cuts, timer, events,
                frame_errors, similarities, video_cfg,
            )  # fmt: skip
            swapped += int(did_swap)
            processed += 1
            frame_ms.append((time.perf_counter() - t0) * 1000.0)
            for name, ms in timer.timings.items():
                stage_samples.setdefault(name, []).append(ms)
            frames_out.put((frame, out_rgb))
            if progress is not None:
                progress(processed, info.frames)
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
        sampler.__exit__(None, None, None)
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


def _process_frame(
    frame: VideoFrame,
    pipeline: Any,
    identity: Any,
    tracker: TargetTracker,
    temporal: _Temporal,
    cuts: SceneCutDetector,
    timer: StageTimer,
    events: Counter[str],
    frame_errors: Counter[str],
    similarities: list[float],
    video_cfg: VideoConfig,
) -> tuple[np.ndarray, bool]:
    rgb = frame.rgb
    with timer.stage("scene_cut"):
        cut = cuts(rgb)
    if cut:
        events["scene_cut"] += 1
        tracker.reset(scene_cut=True)
        temporal.reset()
    with timer.stage("tracking"):
        update = tracker.update(rgb, frame.index, force_detect=cut)
    events[update.event] += 1
    if update.identity_similarity is not None:
        similarities.append(update.identity_similarity)
    if update.face is None or update.points is None:
        return rgb, False
    if update.reacquired:
        temporal.reset()
    points = update.points
    if video_cfg.smoothing:
        scale = float(np.linalg.norm(points[38] - points[88]))
        points = temporal.landmarks(points, frame.time_s, scale)
    face = DetectedFace(
        bbox=update.face.bbox, landmarks=five_points(points), confidence=update.face.confidence
    )
    hints = FaceHints(
        points106=points,
        mouth_open=temporal.mouth(mouth_open_ratio(points)),
        enhance=video_cfg.enhancement,
        reshape=video_cfg.face_shape_morph,
        color_filter=temporal.color,
    )
    try:
        result = pipeline.swap_face(identity, rgb, face, timer, hints)
    except FaceSwapError as exc:  # keep the original frame, never abort the whole video
        frame_errors[exc.code] += 1
        return rgb, False
    return result.image, True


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
