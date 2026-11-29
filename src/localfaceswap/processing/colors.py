"""Bounded LAB mean/std color matching of the swapped crop to the target crop.

Statistics are computed on the same masked region of both aligned crops, excluding
pixels that fall outside the original image. Conversion is done in float32 CIELAB
(no 8-bit LAB quantization). Corrections are clamped to stay conservative
(initial bounds, uncalibrated).
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

# Float CIELAB units: L* in [0, 100], a*/b* roughly [-127, 127].
MAX_MEAN_SHIFT = np.array([10.0, 12.0, 12.0], dtype=np.float32)
STD_RATIO_RANGE = (0.7, 1.4)
MIN_REGION_PIXELS = 64
EPSILON = 1e-3


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def match_color_lab(
    swapped_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    weight_mask: np.ndarray,
    *,
    strength: float = 1.0,
    params_filter: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Return the corrected crop (new array) and the applied per-channel parameters.

    ``params_filter`` maps the per-frame (std_ratio, mean_shift) estimate to the values
    actually applied (the video path passes a temporal EMA); bounds are still enforced.
    """
    region = weight_mask > 0.5
    if int(region.sum()) < MIN_REGION_PIXELS:
        return swapped_rgb.copy(), {"applied": [0.0]}
    lab_s = _rgb_to_lab(swapped_rgb)
    s_px = lab_s[region]
    s_mean = s_px.mean(axis=0)
    lab_r = _rgb_to_lab(reference_rgb)
    r_px = lab_r[region]
    r_mean, r_std = r_px.mean(axis=0), r_px.std(axis=0)
    raw_ratio = r_std / np.maximum(s_px.std(axis=0), EPSILON)
    raw_shift = r_mean - s_mean
    if params_filter is not None:
        raw_ratio, raw_shift = params_filter(raw_ratio, raw_shift)
    ratio = np.clip(raw_ratio, *STD_RATIO_RANGE).astype(np.float32)
    shift = np.clip(raw_shift, -MAX_MEAN_SHIFT, MAX_MEAN_SHIFT).astype(np.float32)
    corrected = (lab_s - s_mean) * ratio + s_mean + shift
    blended = lab_s + float(strength) * (corrected - lab_s)
    blended[..., 0] = np.clip(blended[..., 0], 0.0, 100.0)
    out = _lab_to_rgb(blended)
    applied = {
        "std_ratio": [round(float(v), 4) for v in ratio],
        "mean_shift": [round(float(v), 3) for v in shift],
    }
    return out, applied


# --------------------------------------------------------------------------- local transfer
LOCAL_SIGMA_FRACTION = 0.08  # low-pass scale (fraction of the crop size): lighting, not features
LOCAL_MAX_SHIFT = np.array([30.0, 18.0, 18.0], dtype=np.float32)  # per-pixel LAB clamp
LOCAL_MIN_WEIGHT = 0.05  # below this (relative), fall back to the global offset


def _normalized_blur(values: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    num = cv2.GaussianBlur(values * weight[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(weight, (0, 0), sigma)
    return np.asarray(num / np.maximum(den, 1e-6)[..., None], dtype=np.float32)


def match_color_local(
    swapped_rgb: np.ndarray,
    reference_rgb: np.ndarray,
    weight_swapped: np.ndarray,
    weight_reference: np.ndarray,
    *,
    strength: float = 1.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Spatially varying colour/lighting transfer (low frequencies only).

    The swapped face keeps its own mid/high frequencies (features, texture) and takes the
    target's low-frequency lighting and skin tone, so the face edge meets the target's
    neck/cheeks/forehead without a colour step and one-sided lighting is followed.
    Both low-pass fields are computed by normalized convolution over *skin* samples only
    (weights), so eyes, brows, lips, beard or hair do not tint the result.
    """
    ws = np.asarray(weight_swapped, dtype=np.float32)
    wr = np.asarray(weight_reference, dtype=np.float32)
    if float(ws.sum()) < MIN_REGION_PIXELS or float(wr.sum()) < MIN_REGION_PIXELS:
        return swapped_rgb.copy(), {"applied": [0.0]}
    lab_s = _rgb_to_lab(swapped_rgb)
    lab_r = _rgb_to_lab(reference_rgb)
    sigma = max(1.0, LOCAL_SIGMA_FRACTION * swapped_rgb.shape[0])
    low_s = _normalized_blur(lab_s, ws, sigma)
    low_r = _normalized_blur(lab_r, wr, sigma)
    global_shift = (lab_r * wr[..., None]).sum((0, 1)) / wr.sum() - (lab_s * ws[..., None]).sum(
        (0, 1)
    ) / ws.sum()
    support = np.minimum(cv2.GaussianBlur(ws, (0, 0), sigma), cv2.GaussianBlur(wr, (0, 0), sigma))
    confidence = np.clip(support / max(LOCAL_MIN_WEIGHT * float(support.max()), 1e-6), 0.0, 1.0)
    delta = (low_r - low_s) * confidence[..., None] + global_shift * (1.0 - confidence[..., None])
    delta = np.clip(delta, -LOCAL_MAX_SHIFT, LOCAL_MAX_SHIFT)
    out_lab = lab_s + float(strength) * delta
    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    info = {
        "mode": [1.0],
        "global_shift": [round(float(v), 3) for v in global_shift],
        "max_abs_shift": [round(float(v), 3) for v in np.abs(delta).reshape(-1, 3).max(axis=0)],
    }
    return _lab_to_rgb(out_lab), info


def lock_tone(processed_rgb: np.ndarray, reference_rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Keep ``processed``'s detail but ``reference``'s low-frequency colour (e.g. after a
    restorer that shifts skin tone)."""
    lab_p = _rgb_to_lab(processed_rgb)
    lab_r = _rgb_to_lab(reference_rgb)
    low_p = cv2.GaussianBlur(lab_p, (0, 0), sigma)
    low_r = cv2.GaussianBlur(lab_r, (0, 0), sigma)
    out = lab_p + (low_r - low_p)
    out[..., 0] = np.clip(out[..., 0], 0.0, 100.0)
    return _lab_to_rgb(out)
