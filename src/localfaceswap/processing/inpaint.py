"""Hole filling shared by source cleanup and target hand removal."""

from __future__ import annotations

import cv2
import numpy as np


def membrane_fill(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Laplace (membrane) interpolation of ``hole`` from its boundary.

    Push-pull initialisation (coarse-to-fine normalized averages), then Jacobi iterations
    on the hole's bounding box; thin holes converge in few iterations.
    """
    out = img.astype(np.float32).copy()
    known = (~hole).astype(np.float32)
    levels: list[tuple[np.ndarray, np.ndarray]] = []
    im: np.ndarray = out * known[..., None]
    w: np.ndarray = known
    while min(w.shape) > 8:
        levels.append((im, w))
        im, w = np.asarray(cv2.pyrDown(im)), np.asarray(cv2.pyrDown(w))
    est = im / np.maximum(w, 1e-6)[..., None]
    for im_l, w_l in reversed(levels):
        up = cv2.resize(est, (w_l.shape[1], w_l.shape[0]), interpolation=cv2.INTER_LINEAR)
        weight = np.clip(w_l * 4.0, 0.0, 1.0)[..., None]
        est = (im_l / np.maximum(w_l, 1e-6)[..., None]) * weight + up * (1.0 - weight)
    out[hole] = est[hole]
    ys, xs = np.nonzero(hole)
    y0, y1 = max(int(ys.min()) - 1, 0), min(int(ys.max()) + 2, hole.shape[0])
    x0, x1 = max(int(xs.min()) - 1, 0), min(int(xs.max()) + 2, hole.shape[1])
    box, box_hole = out[y0:y1, x0:x1], hole[y0:y1, x0:x1]
    width = float(np.max(cv2.distanceTransform(box_hole.astype(np.uint8), cv2.DIST_L2, 3)))
    kernel = np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]], np.float32)
    for _ in range(int(min(400, 20 + 6 * width * width))):
        smoothed = cv2.filter2D(box, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        box[box_hole] = smoothed[box_hole]
    return out
