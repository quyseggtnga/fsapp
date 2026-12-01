"""3D face mesh (MediaPipe Face Landmarker / Face Mesh V2, LiteRT).

The ``face_landmarks_detector.tflite`` model of Google's ``face_landmarker.task`` bundle
(Apache-2.0) predicts 478 landmarks with depth from a 256 px crop. The crop is built from
the pipeline's own detection (SCRFD box + 5 points, the bundle's face detector is unused):
rotated so the eyes are level, square, 1.5x the face box (MediaPipe's detection-to-ROI).
Points come back in image pixels; ``z`` is in the same pixel scale (relative depth, smaller
= closer to the camera). Not suitable beyond ~80 deg yaw or < 50 % visible (model card).
"""

from __future__ import annotations

import threading
import zipfile
from typing import Any

import cv2
import numpy as np

from localfaceswap.exceptions import InferenceError, ModelLoadError

MESH_FILE = "face_landmarks_detector.tflite"
INPUT_SIZE = 256
NUM_POINTS = 478
ROI_SCALE = 1.5
PRESENCE_SCORE = 0.5


def _interpreter(model: bytes) -> Any:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:  # optional extra
        raise ModelLoadError(
            "the 3D face mesh needs LiteRT: pip install 'localfaceswap[hands]'"
        ) from exc
    interpreter = Interpreter(model_content=model, num_threads=1)
    interpreter.allocate_tensors()
    return interpreter


class FaceMesh3D:
    def __init__(self, task_path: str) -> None:
        try:
            with zipfile.ZipFile(task_path) as bundle:
                model = bundle.read(MESH_FILE)
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            raise ModelLoadError("face_landmarker.task is not a valid MediaPipe bundle") from exc
        self._mesh = _interpreter(model)
        shapes = {tuple(d["shape"]) for d in self._mesh.get_output_details()}
        if tuple(self._mesh.get_input_details()[0]["shape"]) != (1, INPUT_SIZE, INPUT_SIZE, 3) or (
            (1, 1, 1, NUM_POINTS * 3) not in shapes
        ):
            raise ModelLoadError("face mesh model does not match the expected contract")
        self._lock = threading.Lock()  # LiteRT interpreters are not thread-safe

    @staticmethod
    def roi_transform(five: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
        """Image -> 256 px crop affine: eyes level, square ROI of 1.5x the face box."""
        le, re = np.asarray(five[0], np.float64), np.asarray(five[1], np.float64)
        angle = float(np.arctan2(re[1] - le[1], re[0] - le[0]))
        x0, y0, x1, y1 = bbox
        centre = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        size = max(x1 - x0, y1 - y0) * ROI_SCALE
        cos, sin = np.cos(angle), np.sin(angle)
        scale = INPUT_SIZE / max(size, 1.0)
        rot = np.array([[cos, sin], [-sin, cos]]) * scale
        shift = np.array([INPUT_SIZE / 2.0, INPUT_SIZE / 2.0]) - rot @ centre
        return np.hstack([rot, shift[:, None]])

    def estimate(
        self, image_rgb: np.ndarray, five: np.ndarray, bbox: tuple[float, float, float, float]
    ) -> tuple[np.ndarray, float]:
        """(478 x 3 points in image pixels, presence score)."""
        m = self.roi_transform(five, bbox)
        crop = cv2.warpAffine(image_rgb, m, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)  # fmt: skip
        x = (crop.astype(np.float32) / 255.0)[None]
        with self._lock:
            interp = self._mesh
            interp.set_tensor(interp.get_input_details()[0]["index"], x)
            interp.invoke()
            outs = {tuple(d["shape"]): interp.get_tensor(d["index"]).copy()
                    for d in interp.get_output_details()}  # fmt: skip
        pts = outs[(1, 1, 1, NUM_POINTS * 3)].reshape(NUM_POINTS, 3).astype(np.float64)
        logit = float(np.ravel(outs.get((1, 1, 1, 1), np.array([10.0])))[0])
        presence = float(1.0 / (1.0 + np.exp(-logit)))
        if not np.all(np.isfinite(pts)):
            raise InferenceError("face mesh returned non-finite landmarks")
        inv = cv2.invertAffineTransform(m)
        xy = pts[:, :2] @ inv[:, :2].T + inv[:, 2]
        z = pts[:, 2] / abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) ** 0.5  # crop -> image scale
        return np.column_stack([xy, z]).astype(np.float32), presence
