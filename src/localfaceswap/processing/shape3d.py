"""3D face-shape transfer for InSwapper (MediaPipe 478-point mesh).

InSwapper only receives the source's identity embedding and re-renders the *target's*
geometry, so the target's face shape stays. The 2D morph (face_shape.py) moves the jaw
contour in a canonical 2D frame and fades out with yaw. Here both faces get a 3D mesh:

1. the source mesh is aligned to the target mesh with a 3D similarity (Umeyama) on the
   non-expression vertices, i.e. rotated into the target's head pose;
2. the per-vertex difference (aligned source - target) is the source's shape expressed in
   the target pose; eyes, brows, lips and irises are excluded (expression, not shape) and
   their neighbours ramp in;
3. only vertices visible in the target (no closer vertex in front of them) move; moves are
   scaled by ``strength`` and clamped;
4. the target image is warped (TPS) so the visible face takes the source shape before the
   swap, consistently at any yaw the mesh handles (< ~80 deg).

It cannot create pixels for parts the target hides (a covered eye stays covered).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# MediaPipe face-mesh topology (canonical 468-point mesh + 10 iris points).
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54,
             103, 67, 109]  # fmt: skip
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270,
        409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311,
        310, 415]  # fmt: skip
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
IRISES = list(range(468, 478))
EXPRESSION = sorted(set(LIPS + LEFT_EYE + RIGHT_EYE + LEFT_BROW + RIGHT_BROW + IRISES))
EYE_CENTRES = (468, 473)  # iris centres (inter-ocular distance)

RAMP = 0.25  # vertices within this x IOD of an expression vertex move partially
OCCLUSION_RADIUS = 0.06  # x IOD: a closer vertex this near in 2D hides a vertex ...
OCCLUSION_DEPTH = 0.15  # ... when it is at least this much (x IOD) closer to the camera
MOVE_STEP = 2  # every 2nd moving vertex is a TPS control point (enough, smooth field)


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) minimising |s R src + t - dst| (3D, reflection-free)."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    a, b = src - mu_s, dst - mu_d
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1.0
    rot = u @ sign @ vt
    var = float((a * a).sum() / len(src))
    scale = float(np.trace(np.diag(d) @ sign)) / max(var, 1e-12)
    return scale, rot, mu_d - scale * rot @ mu_s


def visible_vertices(mesh: np.ndarray, iod: float) -> np.ndarray:
    """Vertices not hidden by a clearly closer vertex at (almost) the same 2D position."""
    xy, z = mesh[:, :2], mesh[:, 2]
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    near = d2 < (OCCLUSION_RADIUS * iod) ** 2
    closer = z[None, :] < z[:, None] - OCCLUSION_DEPTH * iod
    return ~np.any(near & closer, axis=1)


def shape_transfer(
    source_mesh: np.ndarray, target_mesh: np.ndarray, strength: float, max_shift: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(moving target points, their desired positions, fixed points, info) in image px.

    ``max_shift``: per-point limit as a fraction of the target face size.
    """
    src = np.asarray(source_mesh, np.float64)
    tgt = np.asarray(target_mesh, np.float64)
    iod = float(np.linalg.norm(tgt[EYE_CENTRES[0], :2] - tgt[EYE_CENTRES[1], :2]))
    iod = max(iod, 1.0)
    rigid = np.setdiff1d(np.arange(len(tgt)), EXPRESSION)
    scale, rot, shift = umeyama(src[rigid], tgt[rigid])
    aligned = (scale * (rot @ src.T)).T + shift
    diff = aligned - tgt
    # expression vertices do not move; their neighbours ramp in (no tearing at the features)
    dist = np.sqrt(((tgt[:, None, :] - tgt[None, EXPRESSION, :]) ** 2).sum(-1)).min(axis=1)
    weight = np.clip(dist / (RAMP * iod), 0.0, 1.0)
    weight[EXPRESSION] = 0.0
    visible = visible_vertices(tgt, iod)
    move = diff[:, :2] * (weight * float(strength))[:, None]
    oval = tgt[FACE_OVAL, :2]
    size = float(max(oval.max(axis=0) - oval.min(axis=0)))
    limit = max_shift * size
    norms = np.linalg.norm(move, axis=1)
    move *= np.minimum(1.0, limit / np.maximum(norms, 1e-9))[:, None]
    moving = np.flatnonzero(visible & (weight > 0.0))[::MOVE_STEP]
    fixed = np.array([i for i in EXPRESSION if visible[i] and i < 468])
    src_pts = tgt[moving, :2]
    dst_pts = src_pts + move[moving]
    residual = float(np.sqrt((diff[rigid] ** 2).sum(-1).mean()) / iod)
    info = {
        "max_shift_px": round(float(np.linalg.norm(move[moving], axis=1).max(initial=0.0)), 2),
        "mean_shift_px": round(
            float(np.linalg.norm(move[moving], axis=1).mean()) if len(moving) else 0.0, 2
        ),
        "shape_distance_iod": round(residual, 4),
        "visible_share": round(float(visible.mean()), 3),
        "moving_points": int(len(moving)),
    }
    return src_pts, dst_pts, tgt[fixed, :2], info
