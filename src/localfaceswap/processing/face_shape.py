"""Face-shape morph: move the target's jaw/cheek/chin contour toward the source's shape.

InSwapper transfers the inner-face identity but keeps the target's face outline, so a
narrow source face swapped onto a wide target head (or vice versa) looks like "the
source's features inside the target's head". This module reshapes the *target* before
swapping:

* both contours are compared in a canonical frame defined by the 5 inner landmarks
  (eyes, nose, mouth corners), so image size and framing do not matter;
* only the jaw contour moves (tapered to zero at the temples, clamped per point);
  eyes, brows, nose and mouth are anchored, so the swap's alignment is unchanged;
* the displacement field is a thin-plate spline, windowed to zero at the border of a
  local region around the face, so pixels outside that region stay untouched;
* strength fades out with head yaw, and only the horizontal component is used when either
  mouth is open (a dropped jaw is expression, not face shape).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from localfaceswap.analysis.alignment import apply_affine, arcface_template, estimate_similarity
from localfaceswap.analysis.landmarks import JAW_CONTOUR_106, mouth_open_ratio

CANONICAL_SIZE = 128
# Anchored (unmoved) inner landmarks: eyes 33-42/87-96, brows 43-51/97-105, mouth 52-71,
# nose 72-86.
INNER_ANCHORS_106 = list(range(33, 106))
NOSE_TIP_106 = 86
YAW_FADE = 0.6  # strength reaches 0 at |yaw proxy| >= 0.6
MOUTH_OPEN_FOR_SHAPE = 0.06  # above this, only horizontal reshaping
REGION_MARGIN = 0.6  # local warp region = landmark box grown by 60% of its size
TPS_REGULARIZATION = 1e-3
GRID_STEP = 12  # the field is smooth: evaluate every 12 px, then upsample linearly


@dataclass(frozen=True)
class FaceShape:
    """Canonical jaw contour + pose/expression cues of one face (in memory only)."""

    contour: np.ndarray  # (33, 2) canonical coordinates
    yaw: float
    mouth_open: float
    reliability: float = 1.0  # share of contour points not hidden by hair/hands/objects


def _canonical_transform(points106: np.ndarray, five: np.ndarray) -> np.ndarray:
    return estimate_similarity(five, arcface_template(CANONICAL_SIZE))


def yaw_proxy(points106: np.ndarray) -> float:
    left, right = points106[JAW_CONTOUR_106[0]], points106[JAW_CONTOUR_106[-1]]
    width = float(right[0] - left[0])
    if abs(width) < 1e-6:
        return 1.0
    return (float(points106[NOSE_TIP_106][0] - left[0]) / width - 0.5) * 2.0


def describe_shape(points106: np.ndarray, five: np.ndarray) -> FaceShape:
    forward = _canonical_transform(points106, five)
    contour = apply_affine(forward, np.asarray(points106)[JAW_CONTOUR_106])
    return FaceShape(
        contour=contour.astype(np.float32),
        yaw=yaw_proxy(np.asarray(points106)),
        mouth_open=mouth_open_ratio(np.asarray(points106)),
    )


def _taper(n: int) -> np.ndarray:
    """0 at both temples, 1 at the chin (contour runs temple -> chin -> temple)."""
    t = np.linspace(0.0, 1.0, n)
    return np.sqrt(np.sin(np.pi * t))


def target_contour(
    target_points: np.ndarray,
    target_five: np.ndarray,
    source: FaceShape,
    strength: float,
    max_shift: float,
    gate: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Desired jaw contour (image coordinates) and diagnostics.

    ``gate(start, end)`` returns a factor in [0, 1] per point that scales the move (used to
    forbid pushing the face outline outward over hair/background).
    """
    target = describe_shape(target_points, target_five)
    pose = max(abs(target.yaw), abs(source.yaw))
    effective = float(
        strength * np.clip(1.0 - pose / YAW_FADE, 0.0, 1.0) * np.clip(source.reliability, 0.0, 1.0)
    )
    delta = (source.contour - target.contour) * _taper(len(JAW_CONTOUR_106))[:, None]
    if max(target.mouth_open, source.mouth_open) > MOUTH_OPEN_FOR_SHAPE:
        delta[:, 1] = 0.0  # jaw drop is expression, not shape
    limit = max_shift * CANONICAL_SIZE
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    delta = delta * np.minimum(1.0, limit / np.maximum(norms, 1e-6))
    desired_canonical = target.contour + effective * delta
    forward = _canonical_transform(target_points, target_five)
    inverse = cv2.invertAffineTransform(forward)
    desired = apply_affine(inverse, desired_canonical)
    start = np.asarray(target_points, dtype=np.float64)[JAW_CONTOUR_106]
    blocked = 0
    if gate is not None:
        factors = np.clip(gate(start, desired), 0.0, 1.0)
        desired = start + (desired - start) * factors[:, None]
        blocked = int((factors < 0.5).sum())
    src_w = float(np.ptp(source.contour[:, 0]))
    tgt_w = float(np.ptp(target.contour[:, 0]))
    info = {
        "strength": round(effective, 3),
        "width_ratio_source_target": round(src_w / max(tgt_w, 1e-6), 3),
        "max_shift_px": round(float(np.linalg.norm(desired - start, axis=1).max()), 2),
        "outward_blocked_points": blocked,
    }
    return desired.astype(np.float32), info


def _tps_fit(ctrl: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(ctrl)
    d = np.linalg.norm(ctrl[:, None, :] - ctrl[None, :, :], axis=-1)
    k = np.where(d > 0, d**2 * np.log(np.maximum(d, 1e-12)), 0.0) + TPS_REGULARIZATION * np.eye(n)
    p = np.hstack([np.ones((n, 1)), ctrl])
    a = np.zeros((n + 3, n + 3))
    a[:n, :n], a[:n, n:], a[n:, :n] = k, p, p.T
    rhs = np.zeros((n + 3, values.shape[1]))
    rhs[:n] = values
    sol = np.linalg.solve(a, rhs)
    return sol[:n], sol[n:]


def _tps_eval(ctrl: np.ndarray, w: np.ndarray, aff: np.ndarray, pts: np.ndarray) -> np.ndarray:
    diff = pts.astype(np.float32)[:, None, :] - ctrl.astype(np.float32)[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    u = 0.5 * d2 * np.log(np.maximum(d2, 1e-12))  # r^2 log r = 0.5 r^2 log r^2
    return np.asarray(u @ w.astype(np.float32) + aff[0] + pts @ aff[1:])


def warp_contour(
    image_rgb: np.ndarray,
    points106: np.ndarray,
    desired_contour: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return (reshaped image copy, modified region). Inner landmarks stay fixed."""
    pts = np.asarray(points106, dtype=np.float64)
    return warp_points(
        image_rgb, pts[JAW_CONTOUR_106], desired_contour, pts[INNER_ANCHORS_106], pts
    )


def warp_points(
    image_rgb: np.ndarray,
    current: np.ndarray,
    desired: np.ndarray,
    fixed: np.ndarray,
    extent: np.ndarray,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Warp so ``current`` points land on ``desired`` while ``fixed`` points stay (TPS).

    The field is windowed to zero at the border of the ``extent`` box grown by
    REGION_MARGIN, so pixels outside that region are untouched. Returns (image copy,
    modified region).
    """
    pts = np.asarray(extent, dtype=np.float64)
    moved = np.asarray(desired, dtype=np.float64)
    height, width = image_rgb.shape[:2]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    grow = (hi - lo) * REGION_MARGIN
    x0, y0 = np.maximum(np.floor(lo - grow), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(hi + grow), [width, height]).astype(int)
    out = image_rgb.copy()
    if x1 - x0 < 8 or y1 - y0 < 8 or len(moved) == 0:
        return out, (0, 0, 0, 0)
    origin = np.array([x0, y0], dtype=np.float64)
    fixed = np.asarray(fixed, dtype=np.float64).reshape(-1, 2)
    # backward mapping: at the destination (moved) points sample the original points
    ring = np.array(
        [[x, y] for x in np.linspace(x0, x1, 6) for y in (y0, y1)]
        + [[x, y] for y in np.linspace(y0, y1, 6)[1:-1] for x in (x0, x1)]
    )
    ctrl = np.vstack([moved, fixed, ring]) - origin
    disp = np.vstack(
        [np.asarray(current, dtype=np.float64) - moved, np.zeros((len(fixed) + len(ring), 2))]
    )
    w, aff = _tps_fit(ctrl, disp)
    gw, gh = (x1 - x0) // GRID_STEP + 2, (y1 - y0) // GRID_STEP + 2
    # sample at the cell centres that cv2.resize(INTER_LINEAR) interpolates from
    gy, gx = np.mgrid[0:gh, 0:gw].astype(np.float64) * GRID_STEP + (GRID_STEP - 1) / 2.0
    field = _tps_eval(ctrl, w, aff, np.stack([gx.ravel(), gy.ravel()], axis=1))
    field = field.reshape(gh, gw, 2).astype(np.float32)
    field = cv2.resize(field, (gw * GRID_STEP, gh * GRID_STEP), interpolation=cv2.INTER_LINEAR)
    field = field[: y1 - y0, : x1 - x0]
    # window: 1 in the middle of the region, smoothly 0 at its border (no seams)
    yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0].astype(np.float32)
    edge = np.minimum(np.minimum(xx, yy), np.minimum((x1 - x0 - 1) - xx, (y1 - y0 - 1) - yy))
    ramp = max(4.0, 0.2 * float(min(x1 - x0, y1 - y0)))
    window = np.clip(edge / ramp, 0.0, 1.0)
    window = window * window * (3.0 - 2.0 * window)
    field *= window[..., None]
    map_x = (xx + float(x0) + field[..., 0]).astype(np.float32)
    map_y = (yy + float(y0) + field[..., 1]).astype(np.float32)
    warped = cv2.remap(
        image_rgb, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT
    )
    out[y0:y1, x0:x1] = warped
    return out, (int(x0), int(y0), int(x1), int(y1))
