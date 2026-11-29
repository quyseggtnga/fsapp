"""Temporal consistency helpers: landmark smoothing, color EMA, hysteresis, scene cuts.

All state is reset at scene cuts and when a track is (re)acquired, so smoothing never
carries information across unrelated shots.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """One Euro filter on a point array, speed measured in face-size units per second.

    Low speed -> strong smoothing (removes jitter); high speed -> little smoothing (no
    lag/ghosting on fast motion). Timestamps come from the video, so VFR is handled.
    """

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def __call__(self, x: np.ndarray, t: float, scale: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None or self._t is None or self._dx is None or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x.astype(np.float32)
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        speed = float(np.linalg.norm(self._dx, axis=-1).mean()) / max(scale, 1e-6)
        cutoff = self.min_cutoff + self.beta * speed
        a = _alpha(cutoff, dt)
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x.astype(np.float32)


class EmaFilter:
    """Exponential moving average for (std_ratio, mean_shift) color parameters."""

    def __init__(self, history_weight: float) -> None:
        self.history_weight = history_weight
        self.reset()

    def reset(self) -> None:
        self._state: tuple[np.ndarray, np.ndarray] | None = None

    def __call__(self, ratio: np.ndarray, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._state is None:
            self._state = (np.asarray(ratio, np.float64), np.asarray(shift, np.float64))
        else:
            w = self.history_weight
            self._state = (
                w * self._state[0] + (1 - w) * np.asarray(ratio),
                w * self._state[1] + (1 - w) * np.asarray(shift),
            )
        return self._state


class Hysteresis:
    """Boolean state with separate on/off thresholds (avoids mouth-mask flicker)."""

    def __init__(self, on: float, off: float) -> None:
        self.on, self.off = on, off
        self.state = False

    def reset(self) -> None:
        self.state = False

    def __call__(self, value: float) -> bool:
        if self.state and value < self.off:
            self.state = False
        elif not self.state and value > self.on:
            self.state = True
        return self.state


class SceneCutDetector:
    """HSV histogram correlation between consecutive downscaled frames."""

    SIZE = (64, 36)

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._prev = None

    def __call__(self, rgb: np.ndarray) -> bool:
        small = cv2.resize(rgb, self.SIZE, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        prev, self._prev = self._prev, hist
        if prev is None:
            return False
        return float(cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL)) < self.threshold
