"""Landmarks: 5-point validation, face quality flags and the 106-point estimator.

Thresholds are conservative initial values (not calibrated); quality flags are
warnings only and never silently change the output.
"""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.onnx import OnnxSession
from localfaceswap.types import DetectedFace

MIN_EYE_DISTANCE_PX = 2.0
LANDMARK_BBOX_MARGIN = 0.5
SMALL_FACE_PX = 64


def landmarks_valid(face: DetectedFace) -> bool:
    """Geometric sanity checks for a 5-point landmark set."""
    lm = np.asarray(face.landmarks)
    if lm.shape != (5, 2) or not np.all(np.isfinite(lm)):
        return False
    left_eye, right_eye = lm[0], lm[1]
    if float(np.linalg.norm(right_eye - left_eye)) < MIN_EYE_DISTANCE_PX:
        return False
    if left_eye[0] >= right_eye[0]:
        return False
    x1, y1, x2, y2 = face.bbox
    if x2 <= x1 or y2 <= y1:
        return False
    mx = (x2 - x1) * LANDMARK_BBOX_MARGIN
    my = (y2 - y1) * LANDMARK_BBOX_MARGIN
    inside_x = (lm[:, 0] >= x1 - mx) & (lm[:, 0] <= x2 + mx)
    inside_y = (lm[:, 1] >= y1 - my) & (lm[:, 1] <= y2 + my)
    return bool(np.all(inside_x & inside_y))


def quality_flags(face: DetectedFace, role: str, crop_size: int | None = None) -> list[str]:
    """Return warning flags such as ``source_face_small``."""
    flags: list[str] = []
    short_side = min(face.width, face.height)
    if short_side < SMALL_FACE_PX:
        flags.append(f"{role}_face_small")
    if crop_size is not None and short_side > 3 * crop_size:
        flags.append(f"{role}_face_upscaled_from_{crop_size}px_crop")
    return flags


# --------------------------------------------------------------------------- 106 points
# InsightFace 2d106det index groups (verified visually on a frontal face).
JAW_CONTOUR_106 = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0,
                   24, 23, 22, 21, 20, 19, 18, 32, 31, 30, 29, 28, 27, 26, 25, 17]  # fmt: skip
EYEBROWS_106 = [43, 48, 49, 51, 50, 102, 103, 104, 105, 101]
INNER_MOUTH_106 = [65, 66, 62, 70, 69, 57, 60, 54]
MOUTH_CORNERS_106 = (52, 61)
_INNER_LIP_PAIRS_106 = ((62, 60), (66, 54), (70, 57))  # (upper inner, lower inner)

LANDMARK_106_INPUT = 192


def mouth_open_ratio(points: np.ndarray) -> float:
    """Mean inner-lip gap divided by mouth width (0 = closed)."""
    width = float(np.linalg.norm(points[MOUTH_CORNERS_106[0]] - points[MOUTH_CORNERS_106[1]]))
    if width < 1e-6:
        return 0.0
    gaps = [float(np.linalg.norm(points[a] - points[b])) for a, b in _INNER_LIP_PAIRS_106]
    return sum(gaps) / len(gaps) / width


class Landmark106Detector:
    """InsightFace ``2d106det`` adapter returning 106 points in image coordinates."""

    def __init__(self, session: OnnxSession) -> None:
        shape = session.inputs[0].shape if session.inputs else ()
        out_shape = session.outputs[0].shape if session.outputs else ()
        if (
            len(session.inputs) != 1
            or len(shape) != 4
            or tuple(shape[1:]) != (3, LANDMARK_106_INPUT, LANDMARK_106_INPUT)
            or len(out_shape) != 2
            or out_shape[1] != 212
        ):
            raise ModelLoadError(f"'{session.model_id}' does not match the 2d106det contract")
        self.session = session

    def estimate(self, image_rgb: np.ndarray, face: DetectedFace) -> np.ndarray:
        x1, y1, x2, y2 = face.bbox
        size = max(x2 - x1, y2 - y1) * 1.5
        if size <= 1:
            raise InferenceError("face box too small for landmark estimation")
        scale = LANDMARK_106_INPUT / size
        half = LANDMARK_106_INPUT / 2.0
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        forward = np.array([[scale, 0.0, half - cx * scale], [0.0, scale, half - cy * scale]])
        crop = cv2.warpAffine(
            image_rgb, forward, (LANDMARK_106_INPUT, LANDMARK_106_INPUT), borderValue=(0, 0, 0)
        )
        blob = crop.astype(np.float32).transpose(2, 0, 1)[None]  # graph applies Sub/Mul itself
        (pred,) = self.session.run({self.session.input_names[0]: np.ascontiguousarray(blob)})
        points = (pred.reshape(-1, 2).astype(np.float64) + 1.0) * half
        if points.shape != (106, 2):
            raise InferenceError("landmark model returned an unexpected shape")
        inverse = cv2.invertAffineTransform(forward)
        return (points @ inverse[:, :2].T + inverse[:, 2]).astype(np.float32)
