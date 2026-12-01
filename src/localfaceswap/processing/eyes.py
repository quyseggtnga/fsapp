"""Eye refinement after the swap: fit the eye contours to the target, restore eye detail.

InSwapper renders the eyes from the target crop and the source identity embedding, at
128 px. Two things go wrong on close-ups: (1) the eye opening partly follows the source
(FFHQ development: ~16 % of the source-target eye-aspect difference leaks, more on strong
squints), so a smiling source makes narrower eyes than the target's; (2) the eyes come out
soft (eye Laplacian variance ~0.6x the target's), so they look hazy rather than clear.
``fit_eye_contours`` moves the result's 106-point eye contours towards the target's
(``strength``), with brows and a ring around each eye fixed (local TPS warp). Adding the
target's fine eye detail was tried and dropped: the restored eyes already carry more fine
detail than the target, and replacing it made them softer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from localfaceswap.analysis.landmarks import EYEBROWS_106
from localfaceswap.processing.face_shape import warp_points

EYE_LEFT_106 = list(range(33, 43))
EYE_RIGHT_106 = list(range(87, 97))
RING = 1.1  # fixed ring around each eye, radius in eye widths
RING_POINTS = 10
MAX_MOVE = 0.25  # per-point move limit, x eye width


def eye_aspect(points: np.ndarray, idx: list[int]) -> float:
    e = np.asarray(points, np.float64)[idx]
    e = e - e.mean(axis=0)
    _, _, vt = np.linalg.svd(e, full_matrices=False)
    proj = e @ vt.T
    return float(np.ptp(proj[:, 1]) / max(float(np.ptp(proj[:, 0])), 1e-6))


def fit_eye_contours(
    image: np.ndarray, result_points: np.ndarray, target_points: np.ndarray, strength: float
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict[str, Any]]:
    """Warp ``image`` so its eye contours move ``strength`` of the way to the target's."""
    res = np.asarray(result_points, np.float64)
    tgt = np.asarray(target_points, np.float64)
    current, desired, fixed = [], [], [res[EYEBROWS_106]]
    info: dict[str, Any] = {}
    for name, idx in (("left", EYE_LEFT_106), ("right", EYE_RIGHT_106)):
        cur, goal = res[idx], tgt[idx]
        width = float(np.ptp(cur[:, 0])) or 1.0
        move = (goal - cur) * float(strength)
        norms = np.linalg.norm(move, axis=1)
        move *= np.minimum(1.0, MAX_MOVE * width / np.maximum(norms, 1e-9))[:, None]
        current.append(cur)
        desired.append(cur + move)
        centre = cur.mean(axis=0)
        ang = np.linspace(0, 2 * np.pi, RING_POINTS, endpoint=False)
        fixed.append(centre + RING * width * np.stack([np.cos(ang), np.sin(ang)], axis=1))
        info[name] = {
            "aspect_before": round(eye_aspect(res, idx), 3),
            "aspect_target": round(eye_aspect(tgt, idx), 3),
            "max_move_px": round(float(np.max(np.linalg.norm(move, axis=1))), 2),
        }
    cur_all, des_all = np.vstack(current), np.vstack(desired)
    if float(np.abs(des_all - cur_all).max()) < 0.5:
        return image, None, info
    fixed_all = np.vstack(fixed)
    warped, roi = warp_points(image, cur_all, des_all, fixed_all, fixed_all)
    return warped, roi, info
