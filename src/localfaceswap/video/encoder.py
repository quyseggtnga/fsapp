"""Video encoding (H.264 via libx264) and audio muxing (stream copy).

Frames are encoded with their *source* timestamps and time base, so constant and
variable frame rates are preserved. Audio streams are copied without re-encoding
from the original file into the final container.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from localfaceswap.exceptions import OutputWriteError
from localfaceswap.io.metadata import EDITED_LABEL, SOFTWARE_LABEL
from localfaceswap.video.decoder import import_av

OUTPUT_EXTENSIONS = {".mp4", ".mkv", ".mov"}


class VideoEncoder:
    """Silent H.264 encoder preserving the source time base and timestamps."""

    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        average_rate: Fraction,
        time_base: Fraction,
        crf: int,
        preset: str,
        threads: int,
    ) -> None:
        av = import_av()
        self._av = av
        try:
            self._container = av.open(str(path), "w")
            stream = self._container.add_stream("libx264", rate=average_rate)
        except Exception as exc:
            raise OutputWriteError(f"cannot create video encoder: {type(exc).__name__}") from exc
        stream.width, stream.height = width, height
        # yuv420p needs even dimensions; fall back to 4:4:4 to keep the exact frame size.
        stream.pix_fmt = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
        stream.time_base = time_base
        stream.codec_context.time_base = time_base
        options = {"crf": str(crf), "preset": preset}
        if threads > 0:
            options["threads"] = str(threads)
        stream.options = options
        self._stream: Any = stream
        self.frames = 0
        self._next_pts = 0
        self._frame_step = max(1, int(round(1 / (float(average_rate) * float(time_base)))))

    def write(self, rgb: np.ndarray, pts: int | None, time_base: Fraction) -> None:
        frame = self._av.VideoFrame.from_ndarray(rgb, format="rgb24")
        if pts is None:  # missing timestamps: synthesize a constant-rate sequence
            pts = self._next_pts
        frame.pts = pts
        frame.time_base = time_base
        self._next_pts = pts + self._frame_step
        try:
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        except Exception as exc:
            raise OutputWriteError(f"video encoding failed: {type(exc).__name__}") from exc
        self.frames += 1

    def close(self) -> None:
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()


def mux_audio(silent_video: Path, original: Path, output: Path) -> int:
    """Copy the encoded video + all original audio streams into ``output``.

    Returns the number of audio streams copied. Adds an edited-content label to the
    container metadata (removable; not tamper-proof).
    """
    av = import_av()
    try:
        with (
            av.open(str(silent_video)) as video_in,
            av.open(str(original)) as audio_in,
            av.open(str(output), "w") as out,
        ):
            out.metadata["comment"] = EDITED_LABEL
            out.metadata["encoder_note"] = SOFTWARE_LABEL
            v_in = video_in.streams.video[0]
            v_out = out.add_stream_from_template(v_in)
            audio_map = {s.index: out.add_stream_from_template(s) for s in audio_in.streams.audio}
            for packet in video_in.demux(v_in):
                if packet.size == 0:  # flush packet; B-frame streams may lack DTS
                    continue
                packet.stream = v_out
                out.mux(packet)
            if audio_map:
                for packet in audio_in.demux(*audio_in.streams.audio):
                    if packet.size == 0:  # flush packet; B-frame streams may lack DTS
                        continue
                    packet.stream = audio_map[packet.stream.index]
                    out.mux(packet)
            return len(audio_map)
    except Exception as exc:
        raise OutputWriteError(
            f"muxing video/audio failed ({type(exc).__name__}); try an .mkv output"
        ) from exc
