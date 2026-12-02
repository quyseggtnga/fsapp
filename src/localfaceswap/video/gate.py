"""Per-frame swap confidence and temporal fade (video).

Without a gate every tracked frame is swapped at full strength, including frames where
the face has turned to a near profile (InSwapper paints a frontal-ish face over it), is
only followed by coasting landmarks after the detector lost it, or was only found by the
low fallback detection threshold (mostly hidden). Those frames show a floating source face
that does not sit on the target face.

``frame_score`` rates each frame in [0, 1] (the minimum of the factors below) and
``SwapGate`` turns the scores into a smooth swap strength: it drops quickly
(``fade_out_frames``) and returns more slowly (``fade_in_frames``), so the swap fades
instead of popping on/off. Strength 0 skips the swap for that frame.

* confidence: detector score below ``detection_threshold`` (fallback-only faces) ramps to
  0 at the fallback threshold;
* coasting: full strength for ``gate_coast_frames`` frames, then 0 (the fade continues
  while the landmarks are still followed);
* pose: the yaw proxy of the 106 landmarks ramps from ``gate_yaw_start`` to
  ``gate_yaw_end`` (FFHQ smoke/development: swaps hold up to ~0.8, artefacts from ~0.85);
* landmarks: the 106-point landmarks disagreeing with the detector's 5 points (typical
  0.04-0.06 inter-ocular distances) ramp from 0.15 to 0.35. Measured on detection frames
  and kept for the track's tracked/coasted frames until the next detection: a "face" the
  detector finds on hair, the back of the head or a hand gets landmarks that never agree,
  and scoring only the detection frames let the swap fade back in between them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from localfaceswap.config import SwapConfig, VideoConfig
from localfaceswap.processing.face_shape import yaw_proxy

LANDMARK_OK = 0.15  # 106-point vs detector 5-point disagreement (inter-ocular distances)
LANDMARK_BAD = 0.35
MIN_STRENGTH = 0.02  # below this the frame is not swapped at all


@dataclass(frozen=True)
class FrameScore:
    value: float
    reason: str  # factor that limits the score ("ok" when 1)


def _ramp_down(x: float, start: float, end: float) -> float:
    """1 at ``x <= start``, 0 at ``x >= end``, linear in between."""
    if end <= start:
        return 1.0 if x <= start else 0.0
    return float(np.clip((end - x) / (end - start), 0.0, 1.0))


def frame_score(
    points106: np.ndarray,
    confidence: float,
    coast_age: int,
    landmark_error: float | None,
    swap_cfg: SwapConfig,
    video_cfg: VideoConfig,
) -> FrameScore:
    threshold = swap_cfg.detection_threshold
    fallback = swap_cfg.detection_fallback_threshold or threshold
    factors = {
        "confidence": _ramp_down(-confidence, -threshold, -fallback),
        "coasting": 1.0 if coast_age <= video_cfg.gate_coast_frames else 0.0,
        "pose": _ramp_down(
            abs(yaw_proxy(points106)), video_cfg.gate_yaw_start, video_cfg.gate_yaw_end
        ),  # fmt: skip
        "landmarks": 1.0
        if landmark_error is None
        else _ramp_down(landmark_error, LANDMARK_OK, LANDMARK_BAD),
    }
    reason = min(factors, key=lambda k: factors[k])
    value = factors[reason]
    return FrameScore(value=value, reason=reason if value < 1.0 else "ok")


class SwapGate:
    """Score -> swap strength with asymmetric rate limits (fast out, slower in)."""

    def __init__(self, fade_in_frames: int, fade_out_frames: int) -> None:
        self.step_in = 1.0 / max(1, fade_in_frames)
        self.step_out = 1.0 / max(1, fade_out_frames)
        self.level = 0.0

    def reset(self, level: float) -> None:
        """Jump to ``level`` (track acquired or scene cut: nothing to fade from)."""
        self.level = float(np.clip(level, 0.0, 1.0))

    def step(self, score: float) -> float:
        if score < self.level:
            self.level = max(score, self.level - self.step_out)
        else:
            self.level = min(score, self.level + self.step_in)
        return self.level
