"""SCRFD face detector adapter (InsightFace ``det_10g`` with 5-point landmarks).

Detection runs on a downscaled, aspect-preserving letterboxed copy; boxes and
landmarks are mapped back to original image coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from localfaceswap.analysis.landmarks import landmarks_valid
from localfaceswap.exceptions import ModelLoadError
from localfaceswap.runtime.onnx import OnnxSession
from localfaceswap.types import DetectedFace

STRIDES = (8, 16, 32)
NUM_ANCHORS = 2
INPUT_MEAN = 127.5
INPUT_STD = 128.0


def nms(dets: np.ndarray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression on ``[x1, y1, x2, y2, score]`` rows."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= threshold)[0] + 1]
    return keep


def anchor_centers(size: int, stride: int) -> np.ndarray:
    grid = size // stride
    ys, xs = np.mgrid[:grid, :grid]
    centers = np.stack([xs, ys], axis=-1).astype(np.float32)
    centers = (centers * stride).reshape(-1, 2)
    return np.stack([centers] * NUM_ANCHORS, axis=1).reshape(-1, 2)


def letterbox(image_rgb: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio into a ``size x size`` canvas (top-left aligned)."""
    height, width = image_rgb.shape[:2]
    if height / width > 1:
        new_h, new_w = size, max(1, int(size * width / height))
    else:
        new_w, new_h = size, max(1, int(size * height / width))
    scale = new_h / height
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, scale


def decode_outputs(
    outputs: list[np.ndarray], size: int, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw SCRFD outputs into (boxes Nx4, scores N, kps Nx5x2) in letterbox space."""
    fmc = len(STRIDES)
    boxes_all, scores_all, kps_all = [], [], []
    for idx, stride in enumerate(STRIDES):
        scores = outputs[idx].reshape(-1)
        bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
        kps_preds = outputs[idx + 2 * fmc].reshape(-1, 10) * stride
        centers = anchor_centers(size, stride)
        if centers.shape[0] != scores.shape[0]:
            raise ModelLoadError("detector output size does not match the SCRFD anchor layout")
        pos = np.where(scores >= threshold)[0]
        if pos.size == 0:
            continue
        c = centers[pos]
        d = bbox_preds[pos]
        boxes = np.stack(
            [c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], axis=-1
        )
        k = kps_preds[pos].reshape(-1, 5, 2) + c[:, None, :]
        boxes_all.append(boxes)
        scores_all.append(scores[pos])
        kps_all.append(k)
    if not boxes_all:
        return (
            np.zeros((0, 4), np.float32),
            np.zeros((0,), np.float32),
            np.zeros((0, 5, 2), np.float32),
        )
    return np.concatenate(boxes_all), np.concatenate(scores_all), np.concatenate(kps_all)


class ScrfdDetector:
    """Face detector returning faces in original image coordinates."""

    def __init__(
        self,
        session: OnnxSession,
        *,
        input_sizes: Sequence[int],
        threshold: float,
        nms_threshold: float,
        fallback_threshold: float | None = None,
    ) -> None:
        if len(session.inputs) != 1 or len(session.outputs) != 3 * len(STRIDES):
            raise ModelLoadError(
                f"detector '{session.model_id}' does not match the SCRFD 5-landmark contract"
            )
        shape = session.inputs[0].shape
        if len(shape) != 4 or shape[1] != 3:
            raise ModelLoadError(f"detector '{session.model_id}' expects NCHW 3-channel input")
        self.session = session
        if not input_sizes:
            raise ModelLoadError("detector needs at least one input size")
        self.input_sizes = tuple(input_sizes)
        self.threshold = threshold
        self.nms_threshold = nms_threshold
        if fallback_threshold is not None and fallback_threshold >= threshold:
            raise ModelLoadError("detection fallback threshold must be below the threshold")
        self.fallback_threshold = fallback_threshold

    def _detect_at(
        self, image_rgb: np.ndarray, size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        canvas, scale = letterbox(image_rgb, size)
        blob = ((canvas.astype(np.float32) - INPUT_MEAN) / INPUT_STD).transpose(2, 0, 1)[None]
        outputs = self.session.run({self.session.input_names[0]: np.ascontiguousarray(blob)})
        outputs = [o[0] if o.ndim == 3 else o for o in outputs]
        min_score = self.threshold if self.fallback_threshold is None else self.fallback_threshold
        boxes, scores, kps = decode_outputs(outputs, size, min_score)
        return boxes / scale, scores, kps / scale

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        """Detect at every configured scale and merge duplicates with NMS.

        Faces scoring at least ``threshold`` are returned. Only when there is none, faces
        scoring at least ``fallback_threshold`` are returned instead (heavily occluded faces
        score low). One inference serves both: greedy NMS never lets a lower score suppress
        a higher one, so the confident set is exactly what ``threshold`` alone would give.
        """
        results = [self._detect_at(image_rgb, size) for size in self.input_sizes]
        boxes = np.concatenate([r[0] for r in results])
        scores = np.concatenate([r[1] for r in results])
        kps = np.concatenate([r[2] for r in results])
        if scores.size == 0:
            return []
        keep = nms(np.hstack([boxes, scores[:, None]]).astype(np.float32), self.nms_threshold)
        height, width = image_rgb.shape[:2]
        faces: list[DetectedFace] = []
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            bbox = (
                int(np.clip(round(float(x1)), 0, width)),
                int(np.clip(round(float(y1)), 0, height)),
                int(np.clip(round(float(x2)), 0, width)),
                int(np.clip(round(float(y2)), 0, height)),
            )
            face = DetectedFace(
                bbox=bbox, landmarks=kps[i].astype(np.float32), confidence=float(scores[i])
            )
            if landmarks_valid(face):
                faces.append(face)
        confident = [f for f in faces if f.confidence >= self.threshold]
        return confident if confident else faces
