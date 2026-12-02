"""Temporal consistency helpers: landmark smoothing, color EMA, hysteresis, scene cuts.

All state is reset at scene cuts and when a track is (re)acquired, so smoothing never
carries information across unrelated shots.

Landmark smoothing (``smooth_landmarks``) is *centred*: frame ``i`` is smoothed with the
frames before and after it (the video pipeline delays frames by the window), so there is
no lag behind a moving head. The 106 points are split into the rigid head motion (5-point
similarity: position, scale, roll; this is what places the swapped face) and the
expression (points in the aligned face frame). The rigid part is smoothed strongly with a
local bandwidth chosen per frame (still head: wide linear fit; changing motion: quadratic
fit or a narrower window, picked by estimated bias^2 + variance); the expression is only
lightly smoothed so lips and eyes keep up with speech and blinks.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from localfaceswap.analysis.alignment import (
    apply_affine,
    arcface_template,
    estimate_similarity,
    invert_affine,
)
from localfaceswap.video.tracking import FIVE_FROM_106

# Normalisation frame for the rigid/expression split (any fixed 5-point template works).
_TEMPLATE = arcface_template(112).astype(np.float64)
_TEMPLATE_CENTER = _TEMPLATE.mean(axis=0)
_TEMPLATE_IOD = float(np.linalg.norm(_TEMPLATE[1] - _TEMPLATE[0]))
# Per-frame landmark noise floor (inter-ocular units); measured on two local test clips:
# 0.4-0.6 % IOD for frontal faces (initial value, not calibrated).
NOISE_FLOOR = 0.004
TUKEY_C = 4.685  # robust weights: frames off the local fit by > C x noise get weight 0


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


# ------------------------------------------------------------------ centred smoothing
def _rigid_params(points106: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position x, position y, log scale, roll) of the face and its points in the
    normalised face frame. Position = image point of the template centre."""
    forward = estimate_similarity(np.asarray(points106, np.float64)[FIVE_FROM_106], _TEMPLATE)
    inverse = invert_affine(forward)
    centre = apply_affine(inverse, _TEMPLATE_CENTER[None])[0]
    scale = math.sqrt(abs(float(np.linalg.det(inverse[:, :2]))))
    roll = math.atan2(float(inverse[1, 0]), float(inverse[0, 0]))
    params = np.array([centre[0], centre[1], math.log(max(scale, 1e-9)), roll])
    return params, apply_affine(forward, points106)


def _from_rigid(params: np.ndarray, local: np.ndarray) -> np.ndarray:
    x, y, log_s, roll = (float(v) for v in params)
    s = math.exp(log_s)
    rot = s * np.array([[math.cos(roll), -math.sin(roll)], [math.sin(roll), math.cos(roll)]])
    inverse = np.zeros((2, 3))
    inverse[:, :2] = rot
    inverse[:, 2] = np.array([x, y]) - rot @ _TEMPLATE_CENTER
    return apply_affine(inverse, local)


def _hat(dt: np.ndarray, weights: np.ndarray, degree: int, row: int = 0) -> np.ndarray | None:
    """Row ``row`` of the weighted least-squares hat matrix: coefficient ``row`` of the
    local polynomial = hat @ y. None when the fit is under-determined."""
    keep = weights > 1e-6
    if int(keep.sum()) <= degree or len(np.unique(np.round(dt[keep], 6))) <= degree:
        return None
    design = np.vander(dt, degree + 1, increasing=True)
    wd = design * weights[:, None]
    try:
        normal_inv = np.linalg.inv(design.T @ wd)
    except np.linalg.LinAlgError:
        return None
    return np.asarray((normal_inv @ wd.T)[row])


def _fit_rigid(
    dt: np.ndarray, z: np.ndarray, centre: int, sigma_max: float
) -> tuple[np.ndarray, dict[str, float]]:
    """Smoothed value at dt=0 of each column of ``z`` (inter-ocular units)."""
    gauss = np.exp(-0.5 * (dt / sigma_max) ** 2)
    quad = _hat(dt, gauss, 2)
    curve = _hat(dt, gauss, 2, row=2)
    robust = np.ones(len(dt))
    noise = np.full(z.shape[1], NOISE_FLOOR)
    curvature = np.zeros(z.shape[1])
    if quad is not None and curve is not None:
        design = np.vander(dt, 3, increasing=True)
        coef = np.stack([_hat(dt, gauss, 2, row=k) for k in range(3)]) @ z
        resid = z - design @ coef
        # robust per-frame weights (a single landmark glitch must not bend the fit)
        r = np.linalg.norm(resid, axis=1)
        scale = max(1.4826 * float(np.median(r)), NOISE_FLOOR * 2.0)
        robust = np.clip(1.0 - (r / (TUKEY_C * scale)) ** 2, 0.0, 1.0) ** 2
        robust[centre] = max(robust[centre], 1e-3)  # the frame itself never drops out
        dof = max(float(gauss.sum()) - 3.0, 1.0)
        noise = np.maximum(np.sqrt((gauss[:, None] * resid**2).sum(axis=0) / dof), NOISE_FLOOR)
        a = 2.0 * (curve @ z)
        var_a = 4.0 * noise**2 * float((curve**2).sum())
        curvature = np.sqrt(np.maximum(a**2 - var_a, 0.0))  # significant curvature only
    best = z[centre].copy()
    best_err = noise**2  # raw frame: variance only
    info = {"degree": 0.0, "sigma_s": 0.0}
    for degree in (1, 2):
        for sigma in (sigma_max, sigma_max / 2):
            w = np.exp(-0.5 * (dt / sigma) ** 2) * robust
            hat = _hat(dt, w, degree)
            if hat is None:
                continue
            var = noise**2 * float((hat**2).sum())
            bias = 0.5 * curvature * float(hat @ dt**2) if degree == 1 else 0.0
            err = var + bias**2
            better = err < best_err
            if better.any():
                best = np.where(better, hat @ z, best)
                best_err = np.where(better, err, best_err)
                info = {"degree": float(degree), "sigma_s": float(sigma)}
    return best, info


def smooth_landmarks(
    times: np.ndarray,
    points: np.ndarray,
    centre: int,
    rigid_window: float,
    shape_window: float,
) -> np.ndarray:
    """Centred smoothing of frame ``centre`` from ``points`` (N x 106 x 2) at ``times``.

    All frames must belong to the same track segment (no scene cut / re-acquisition in
    between); ``rigid_window`` / ``shape_window`` are half-widths in seconds (the Gaussian
    sigma is half of it). Returns float32 106 x 2 points.
    """
    times = np.asarray(times, np.float64)
    points = np.asarray(points, np.float64)
    dt = times - times[centre]
    if len(points) < 2 or rigid_window <= 0:
        return points[centre].astype(np.float32)
    params, local = zip(*(_rigid_params(p) for p in points), strict=True)
    q = np.array(params)
    q[:, 3] = q[centre, 3] + (q[:, 3] - q[centre, 3] + np.pi) % (2 * np.pi) - np.pi  # unwrap
    unit = math.exp(q[centre, 2]) * _TEMPLATE_IOD  # one inter-ocular distance in pixels
    z = q.copy()
    z[:, :2] /= unit
    z_s, _ = _fit_rigid(dt, z, centre, rigid_window / 2.0)
    z_s[:2] *= unit
    local_arr = np.array(local)
    if shape_window > 0:
        w = np.exp(-0.5 * (dt / (shape_window / 2.0)) ** 2)
        shape = np.tensordot(w / w.sum(), local_arr, axes=1)
    else:
        shape = local_arr[centre]
    return _from_rigid(z_s, shape).astype(np.float32)


# ------------------------------------------------------------------ face-mask stability
class MaskTemporalFilter:
    """Temporal consistency of the face alpha (aligned-crop space), guided by the target.

    The per-frame mask (landmark polygon x skin/parsing guards x occlusion classes) is
    recomputed on every frame, so its edge flickers where the parser or the skin model
    hesitates (hairline, beard, jaw shadow). The previous frame's mask is warped into the
    current crop (relative alignment transform) and mixed in with weight
    ``history * exp(-(d / sigma)^2)``, where ``d`` is how much the *target* crop changed
    at that pixel: where the target is static the mask may not jump; where it changed (a
    hand arrives, the mouth opens, a blink) the current mask is used as is, so occluders
    are never smeared. Pixels outside the image (``valid``) always take the current mask.
    """

    def __init__(self, history: float, sigma: float = 4.0) -> None:
        self.history = history
        self.sigma = sigma
        self.reset()

    def reset(self) -> None:
        self._state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def __call__(self, mask: np.ndarray, crop: np.ndarray, forward: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, np.float32)
        crop_f = np.asarray(crop, np.float32)
        out = mask
        if self._state is not None and self._state[0].shape == mask.shape and self.history > 0:
            prev_mask, prev_crop, prev_forward = self._state
            size = (mask.shape[1], mask.shape[0])
            rel = np.asarray(forward, np.float64) @ np.vstack(
                [invert_affine(prev_forward), [0.0, 0.0, 1.0]]
            )  # previous crop -> current crop
            linear = cv2.INTER_LINEAR
            warped_mask = cv2.warpAffine(
                prev_mask, rel, size, flags=linear, borderMode=cv2.BORDER_CONSTANT, borderValue=-1.0
            )
            warped_crop = cv2.warpAffine(
                prev_crop, rel, size, flags=linear, borderMode=cv2.BORDER_REPLICATE
            )
            change = np.abs(crop_f - warped_crop).mean(axis=2)
            change = np.asarray(cv2.GaussianBlur(change, (0, 0), max(1.0, mask.shape[0] / 128.0)))
            weight = self.history * np.exp(-((change / self.sigma) ** 2))
            weight[warped_mask < 0] = 0.0  # no history outside the previous crop
            out = (weight * np.maximum(warped_mask, 0.0) + (1.0 - weight) * mask).astype(np.float32)
        self._state = (out, crop_f, np.asarray(forward, np.float64))
        return np.clip(out, 0.0, 1.0)
