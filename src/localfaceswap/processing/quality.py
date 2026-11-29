"""Output validation (quality gate before saving)."""

from __future__ import annotations

import numpy as np

from localfaceswap.exceptions import QualityCheckError


def validate_output(
    result: np.ndarray, target: np.ndarray, roi: tuple[int, int, int, int]
) -> dict[str, float]:
    """Check size/dtype, that the face ROI changed and nothing outside it changed."""
    if result.shape != target.shape:
        raise QualityCheckError(f"output shape {result.shape} differs from target {target.shape}")
    if result.dtype != np.uint8:
        raise QualityCheckError("output must be uint8")
    x0, y0, x1, y1 = roi
    changed = result != target
    roi_changed = int(changed[y0:y1, x0:x1].any(axis=-1).sum())
    changed[y0:y1, x0:x1] = False
    outside_changed = int(changed.any(axis=-1).sum())
    if outside_changed:
        raise QualityCheckError(f"{outside_changed} pixels changed outside the face region")
    if roi_changed == 0:
        raise QualityCheckError("face region is unchanged after swapping")
    roi_diff = np.abs(result[y0:y1, x0:x1].astype(np.int16) - target[y0:y1, x0:x1].astype(np.int16))
    return {
        "roi_changed_pixels": float(roi_changed),
        "roi_mean_abs_diff": round(float(roi_diff.mean()), 4),
        "outside_changed_pixels": 0.0,
    }
