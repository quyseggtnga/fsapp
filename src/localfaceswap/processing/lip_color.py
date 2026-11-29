"""Post-swap lip colour matching (swapped-crop space).

InSwapper's lips often drift from the target's colour (lipstick lost, or lips tinted by
the skin colour transfer, which is sampled on skin only). ``match_lip_color`` shifts the
swapped lips' robust mean colour (float CIELAB) towards the target's lips, with a bounded
shift and a feathered lip mask from the face parser. It is skipped when either lip region
is too small or the two regions disagree in size (parser miss, occlusion, open mouth).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from localfaceswap.processing.colors import _lab_to_rgb, _rgb_to_lab

MAX_LIP_SHIFT = np.array([12.0, 20.0, 15.0], dtype=np.float32)  # L*, a*, b*
LIP_LIGHTNESS_WEIGHT = 0.5  # lip lightness follows the target less (lighting already matched)
MIN_LIP_FRACTION = 0.003  # of the crop area
LIP_AREA_RATIO = (0.4, 2.5)  # swapped / target lip area accepted for matching
LIP_FEATHER = 0.01  # feather sigma (fraction of the crop size)


def match_lip_color(
    swapped_rgb: np.ndarray,
    target_rgb: np.ndarray,
    lips_swapped: np.ndarray,
    lips_target: np.ndarray,
    strength: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Shift the swapped lips' colour towards the target's lips (binary lip masks)."""
    size = swapped_rgb.shape[0]
    area_s, area_t = int(lips_swapped.sum()), int(lips_target.sum())
    min_area = MIN_LIP_FRACTION * size * size
    if strength <= 0 or area_s < min_area or area_t < min_area:
        return swapped_rgb.copy(), {"applied": False, "reason": "lips_not_found"}
    ratio = area_s / area_t
    if not LIP_AREA_RATIO[0] <= ratio <= LIP_AREA_RATIO[1]:
        return swapped_rgb.copy(), {"applied": False, "reason": "lip_regions_disagree"}
    lab_s = _rgb_to_lab(swapped_rgb)
    lab_t = _rgb_to_lab(target_rgb)
    shift = np.median(lab_t[lips_target], axis=0) - np.median(lab_s[lips_swapped], axis=0)
    shift[0] *= LIP_LIGHTNESS_WEIGHT
    shift = np.clip(shift * float(strength), -MAX_LIP_SHIFT, MAX_LIP_SHIFT).astype(np.float32)
    soft = cv2.GaussianBlur(lips_swapped.astype(np.float32), (0, 0), max(0.5, LIP_FEATHER * size))
    lab_s += soft[..., None] * shift
    lab_s[..., 0] = np.clip(lab_s[..., 0], 0.0, 100.0)
    # write back only around the lips (no LAB round-off on untouched pixels)
    region = soft > 1e-3
    out = swapped_rgb.copy()
    out[region] = _lab_to_rgb(lab_s)[region]
    return out, {"applied": True, "shift": [round(float(v), 3) for v in shift]}
