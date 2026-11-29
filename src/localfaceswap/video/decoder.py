"""Video probing and frame decoding (PyAV / FFmpeg).

Frames are decoded one at a time (never the whole video in RAM) and returned as RGB
uint8 with their original timestamps, so variable-frame-rate timing can be preserved.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from localfaceswap.exceptions import InvalidVideoError

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


def import_av() -> Any:
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise InvalidVideoError(
            "video support needs PyAV: install the 'video' extra (pip install -e .[video])"
        ) from exc
    return av


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    average_rate: Fraction
    time_base: Fraction
    frames: int | None
    duration_s: float | None
    codec: str
    pix_fmt: str | None
    audio_streams: int
    variable_frame_rate: bool


@dataclass
class VideoFrame:
    index: int
    pts: int | None
    time_base: Fraction
    time_s: float
    rgb: np.ndarray
    rotation: int


def probe_video(path: str | os.PathLike[str], *, max_frame_pixels: int) -> VideoInfo:
    av = import_av()
    file_path = Path(path)
    if not file_path.is_file():
        raise InvalidVideoError("input video file not found")
    try:
        with av.open(str(file_path)) as container:
            if not container.streams.video:
                raise InvalidVideoError("input has no video stream")
            stream = container.streams.video[0]
            width, height = int(stream.width or 0), int(stream.height or 0)
            if width <= 0 or height <= 0:
                raise InvalidVideoError("input video has invalid dimensions")
            if width * height > max_frame_pixels:
                raise InvalidVideoError(
                    f"video frames have {width * height} pixels, above the limit {max_frame_pixels}"
                )
            avg = stream.average_rate or stream.guessed_rate or Fraction(30, 1)
            guessed = stream.guessed_rate or avg
            vfr = abs(float(avg) - float(guessed)) > 0.01 * float(guessed)
            duration = float(container.duration) / av.time_base if container.duration else None
            return VideoInfo(
                width=width,
                height=height,
                average_rate=Fraction(avg),
                time_base=Fraction(stream.time_base),
                frames=int(stream.frames) or None,
                duration_s=duration,
                codec=stream.codec_context.name,
                pix_fmt=stream.codec_context.pix_fmt,
                audio_streams=len(container.streams.audio),
                variable_frame_rate=vfr,
            )
    except InvalidVideoError:
        raise
    except Exception as exc:  # av.error.* and OSError
        raise InvalidVideoError("input video is corrupt or unreadable") from exc


def _upright(rgb: np.ndarray, rotation: int) -> np.ndarray:
    """Apply display-matrix rotation (degrees, counter-clockwise). NOT TESTED on real files."""
    quarter = int(round(rotation / 90.0)) % 4
    return np.ascontiguousarray(np.rot90(rgb, k=quarter)) if quarter else rgb


def iter_frames(
    path: str | os.PathLike[str], *, max_frames: int | None = None
) -> Iterator[VideoFrame]:
    """Decode frames lazily as RGB uint8 (upright), with original timestamps."""
    av = import_av()
    try:
        container = av.open(str(path))
    except Exception as exc:
        raise InvalidVideoError("input video is corrupt or unreadable") from exc
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = Fraction(stream.time_base)
        for index, frame in enumerate(container.decode(stream)):
            if max_frames is not None and index >= max_frames:
                break
            rotation = int(getattr(frame, "rotation", 0) or 0)
            rgb = _upright(frame.to_ndarray(format="rgb24"), rotation)
            time_s = float(frame.pts * time_base) if frame.pts is not None else 0.0
            yield VideoFrame(index, frame.pts, time_base, time_s, rgb, rotation)
    except InvalidVideoError:
        raise
    except Exception as exc:
        raise InvalidVideoError(f"failed to decode input video: {type(exc).__name__}") from exc
    finally:
        container.close()
