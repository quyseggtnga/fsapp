"""Synthetic test-video generator (PyAV). Faces come from caller-provided images."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Placement:
    image: Path
    size: tuple[int, int]  # (start, end) face tile size in px, interpolated over the scene
    x: tuple[int, int]  # (start, end) top-left x
    y: int


@dataclass
class Scene:
    frames: int
    placements: list[Placement] = field(default_factory=list)
    background: tuple[int, int, int] = (40, 90, 140)


def _canvas(w: int, h: int, color: tuple[int, int, int]) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([color[0] + x * 60 // w, color[1] + y * 60 // h, np.full_like(x, color[2])], -1)
    return np.clip(base, 0, 255).astype(np.uint8)


def render_frames(scenes: list[Scene], width: int, height: int) -> list[np.ndarray]:
    cache: dict[Path, Image.Image] = {}
    frames = []
    for scene in scenes:
        for i in range(scene.frames):
            t = i / max(scene.frames - 1, 1)
            frame = Image.fromarray(_canvas(width, height, scene.background))
            for p in scene.placements:
                img = cache.setdefault(p.image, Image.open(p.image).convert("RGB"))
                size = int(p.size[0] + (p.size[1] - p.size[0]) * t)
                x = int(p.x[0] + (p.x[1] - p.x[0]) * t)
                frame.paste(img.resize((size, size), Image.BILINEAR), (x, p.y))
            frames.append(np.asarray(frame))
    return frames


def write_video(
    path: Path,
    frames: list[np.ndarray],
    *,
    fps: int = 30,
    audio_seconds: float | None = None,
    vfr: bool = False,
) -> list[float]:
    """Encode frames (H.264) with optional sine audio; returns frame timestamps (s)."""
    import av

    height, width = frames[0].shape[:2]
    out = av.open(str(path), "w")
    stream = out.add_stream("libx264", rate=fps)
    stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
    stream.time_base = Fraction(1, 90000)
    stream.codec_context.time_base = stream.time_base
    stream.options = {"crf": "20", "preset": "veryfast"}
    audio = None
    if audio_seconds:  # all streams must exist before the first packet is muxed
        audio = out.add_stream("aac", rate=44100)
        audio.layout = "mono"
    times, pts = [], 0
    step = 90000 // fps
    for i, rgb in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base = pts, stream.time_base
        times.append(pts / 90000)
        pts += int(step * (1.5 if vfr and i % 3 == 0 else 1.0))
        for packet in stream.encode(frame):
            out.mux(packet)
    for packet in stream.encode():
        out.mux(packet)
    if audio is not None and audio_seconds:
        t = np.arange(int(44100 * audio_seconds)) / 44100
        signal = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        for k in range(0, len(signal), 1024):
            chunk = av.AudioFrame.from_ndarray(
                signal[None, k : k + 1024], format="fltp", layout="mono"
            )
            chunk.sample_rate, chunk.pts = 44100, k
            for packet in audio.encode(chunk):
                out.mux(packet)
        for packet in audio.encode():
            out.mux(packet)
    out.close()
    return times
