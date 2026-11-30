"""Hand landmarks (MediaPipe Hand Landmarker, LiteRT) and a hand occluder mask.

Skin-coloured fingers over the face (a hand under the chin, a finger on the cheek) pass
every colour/parsing cue (BiSeNet has no hand class and labels them skin), so the swap
paints face over them. This adapter runs the two TFLite models bundled in Google's
``hand_landmarker.task`` (Apache-2.0) directly with LiteRT:

1. palm detector (192 px, SSD, 2016 anchors) on a face-centred square region;
2. hand landmark model (224 px) on the rotated palm ROI, refined once with the ROI
   derived from its own landmarks (as MediaPipe's tracking graph does).

The 21 landmarks become a filled hand silhouette (palm polygon + finger capsules), used
by the pipeline to keep the target's hand pixels.
"""

from __future__ import annotations

import threading
import zipfile
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from localfaceswap.exceptions import InferenceError, ModelLoadError

DETECTOR_FILE = "hand_detector.tflite"
LANDMARKER_FILE = "hand_landmarks_detector.tflite"
DETECTOR_SIZE = 192
LANDMARK_SIZE = 224
# SSD anchors of the full palm detector (strides 8,16,16,16; 2 anchors per cell).
ANCHOR_STRIDES = (8, 16, 16, 16)
SCORE_CLIP = 100.0
PALM_SCORE = 0.5
NMS_IOU = 0.3
# Hand presence: real hands near faces scored 0.88-0.99 on FFHQ smoke/development, an
# ear false positive 0.78.
PRESENCE_SCORE = 0.85
REGION_FACTORS = (1.5, 2.0, 3.0)  # palm search squares, in face sizes
DEDUP_IOU = 0.4
MAX_HANDS = 4
# Palm box -> landmark ROI (MediaPipe hand_detection_to_roi): rotate wrist->middle MCP
# upright, shift towards the fingers, enlarge to a square.
PALM_ROI_SCALE = 2.6
PALM_ROI_SHIFT = -0.5
# Landmarks -> refined ROI (MediaPipe hand_landmarks_to_roi).
LM_ROI_SCALE = 2.0
LM_ROI_SHIFT = -0.1
# Hand silhouette from landmarks. Widths are fractions of the median MCP spacing
# (index-middle, middle-ring, ring-pinky knuckles), i.e. of the finger pitch: proximal,
# middle and distal phalanx (fingers taper); the thumb chain CMC-MCP-IP-tip.
FINGERS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
FINGER_WIDTHS = (0.9, 0.8, 0.72)
THUMB_WIDTHS = (1.0, 0.95, 0.82)
PALM = (0, 1, 5, 9, 13, 17)  # thumb MCP (2) excluded: a spread thumb would span face skin
MASK_MARGIN = 0.05  # silhouette grown by this x MCP spacing (landmark error)
GAP_CLOSE = 0.25  # close slivers between touching fingers narrower than this x MCP spacing


@dataclass(frozen=True)
class Hand:
    points: np.ndarray  # (21, 2) image coordinates
    presence: float


def _anchors() -> np.ndarray:
    centres = []
    for stride in sorted(set(ANCHOR_STRIDES)):
        per_cell = 2 * ANCHOR_STRIDES.count(stride)
        cells = DETECTOR_SIZE // stride
        ys, xs = np.mgrid[0:cells, 0:cells]
        grid = np.stack([(xs + 0.5) / cells, (ys + 0.5) / cells], -1).reshape(-1, 2)
        centres.append(np.repeat(grid, per_cell, axis=0))
    return np.concatenate(centres).astype(np.float32)


def _interpreter(model: bytes) -> Any:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:  # optional extra
        raise ModelLoadError(
            "hand_protection needs LiteRT: pip install 'localfaceswap[hands]'"
        ) from exc
    interpreter = Interpreter(model_content=model, num_threads=1)
    interpreter.allocate_tensors()
    return interpreter


def _roi_transform(center: np.ndarray, size: float, angle: float, out: int) -> np.ndarray:
    """Affine mapping the rotated square ROI (centre, side, angle) onto out x out."""
    cos, sin = np.cos(angle), np.sin(angle)
    scale = out / size
    # image -> ROI frame: rotate by -angle around the centre, scale, move to out/2
    rot = np.array([[cos, sin], [-sin, cos]]) * scale
    shift = np.array([out / 2.0, out / 2.0]) - rot @ center
    return np.hstack([rot, shift[:, None]]).astype(np.float64)


def _normalize_angle(angle: float) -> float:
    return float(angle - 2 * np.pi * np.floor((angle + np.pi) / (2 * np.pi)))


def _rotation(p0: np.ndarray, p1: np.ndarray) -> float:
    """Angle that turns the p0->p1 direction to point straight up (MediaPipe convention)."""
    return _normalize_angle(np.pi / 2 - np.arctan2(-(p1[1] - p0[1]), p1[0] - p0[0]))


def _square_roi(center: np.ndarray, w: float, h: float, angle: float, shift: float, scale: float):
    # shift along the rotated y axis (towards the fingers), then square + enlarge
    offset = np.array([-np.sin(angle) * shift * h, np.cos(angle) * shift * h])
    return center + offset, max(w, h) * scale


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class HandLandmarker:
    """MediaPipe hand landmarks from the official ``hand_landmarker.task`` bundle."""

    def __init__(self, task_path: str) -> None:
        try:
            with zipfile.ZipFile(task_path) as bundle:
                detector = bundle.read(DETECTOR_FILE)
                landmarker = bundle.read(LANDMARKER_FILE)
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            raise ModelLoadError("hand_landmarker.task is not a valid MediaPipe bundle") from exc
        self._detector = _interpreter(detector)
        self._landmarker = _interpreter(landmarker)
        self._check(
            self._detector, (1, DETECTOR_SIZE, DETECTOR_SIZE, 3), [(1, 2016, 18), (1, 2016, 1)]
        )
        self._check(self._landmarker, (1, LANDMARK_SIZE, LANDMARK_SIZE, 3), [(1, 63), (1, 1)])
        self._anchors = _anchors()
        # LiteRT interpreters are not thread-safe (video workers call detect concurrently)
        self._lock = threading.Lock()

    @staticmethod
    def _check(interp: Any, input_shape: tuple[int, ...], outputs: list[tuple[int, ...]]) -> None:
        shapes = sorted(tuple(d["shape"]) for d in interp.get_output_details())
        if tuple(interp.get_input_details()[0]["shape"]) != input_shape or not all(
            o in shapes for o in outputs
        ):
            raise ModelLoadError("hand landmarker bundle does not match the expected contract")

    @staticmethod
    def _run(interp: Any, x: np.ndarray) -> dict[tuple[int, ...], list[np.ndarray]]:
        interp.set_tensor(interp.get_input_details()[0]["index"], x)
        interp.invoke()
        out: dict[tuple[int, ...], list[np.ndarray]] = {}
        for d in sorted(interp.get_output_details(), key=lambda d: d["name"]):
            out.setdefault(tuple(d["shape"]), []).append(interp.get_tensor(d["index"]).copy())
        return out

    def _palms(self, image_rgb: np.ndarray, region: tuple[int, int, int]) -> list[np.ndarray]:
        """Palm boxes + 7 keypoints (image coords) in a square region (x0, y0, side)."""
        x0, y0, side = region
        m = np.array([[DETECTOR_SIZE / side, 0, -x0 * DETECTOR_SIZE / side],
                      [0, DETECTOR_SIZE / side, -y0 * DETECTOR_SIZE / side]])  # fmt: skip
        crop = cv2.warpAffine(
            image_rgb, m, (DETECTOR_SIZE, DETECTOR_SIZE), flags=cv2.INTER_AREA,
            borderMode=cv2.BORDER_CONSTANT,
        )  # fmt: skip
        x = (crop.astype(np.float32) / 255.0)[None]
        out = self._run(self._detector, x)
        raw = out[(1, 2016, 18)][0][0]
        scores = 1.0 / (
            1.0 + np.exp(-np.clip(out[(1, 2016, 1)][0][0, :, 0], -SCORE_CLIP, SCORE_CLIP))
        )
        keep = np.flatnonzero(scores >= PALM_SCORE)
        if keep.size == 0:
            return []
        anchors = self._anchors[keep]
        reg = raw[keep] / DETECTOR_SIZE
        cx, cy = reg[:, 0] + anchors[:, 0], reg[:, 1] + anchors[:, 1]
        w, h = reg[:, 2], reg[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
        kps = reg[:, 4:].reshape(-1, 7, 2) + anchors[:, None, :]
        order = np.argsort(-scores[keep])
        palms: list[np.ndarray] = []
        used = np.zeros(len(order), bool)
        for i, idx in enumerate(order):  # weighted NMS
            if used[i]:
                continue
            group = [j for j in range(i, len(order)) if not used[j]
                     and _iou(boxes[idx], boxes[order[j]]) > NMS_IOU]  # fmt: skip
            for j in group:
                used[j] = True
            g = order[group]
            wts = scores[keep][g][:, None]
            box = (boxes[g] * wts).sum(0) / wts.sum()
            kp = (kps[g] * wts[:, :, None]).sum(0) / wts.sum()
            vec = np.concatenate([box, kp.reshape(-1)]) * side
            vec[0::2] += x0
            vec[1::2] += y0
            palms.append(vec)
            if len(palms) >= MAX_HANDS:
                break
        return palms

    def _landmarks(self, image_rgb: np.ndarray, center: np.ndarray, size: float, angle: float):
        m = _roi_transform(center, size, angle, LANDMARK_SIZE)
        crop = cv2.warpAffine(image_rgb, m, (LANDMARK_SIZE, LANDMARK_SIZE), flags=cv2.INTER_LINEAR)
        out = self._run(self._landmarker, (crop.astype(np.float32) / 255.0)[None])
        presence = float(np.ravel(out[(1, 1)][0])[0])
        if presence < 0.0 or presence > 1.0:
            presence = float(1.0 / (1.0 + np.exp(-presence)))
        pts = out[(1, 63)][0].reshape(21, 3)[:, :2].astype(np.float64)
        inv = cv2.invertAffineTransform(m)
        return pts @ inv[:, :2].T + inv[:, 2], presence

    def _hand_from_palm(self, image_rgb: np.ndarray, palm: np.ndarray) -> Hand | None:
        box, kp = palm[:4], palm[4:].reshape(7, 2)
        angle = _rotation(kp[0], kp[2])
        centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        centre, size = _square_roi(centre, box[2] - box[0], box[3] - box[1], angle,
                                   PALM_ROI_SHIFT, PALM_ROI_SCALE)  # fmt: skip
        pts, presence = self._landmarks(image_rgb, centre, size, angle)
        if presence < PRESENCE_SCORE:
            return None
        # refine once with the ROI from the landmarks themselves
        angle = _rotation(pts[0], ((pts[5] + pts[13]) / 2 + pts[9]) / 2)
        rot = _roi_transform(np.zeros(2), 1.0, angle, 1)[:, :2]  # image -> hand frame
        local = pts @ rot.T
        lo, hi = local.min(0), local.max(0)
        centre, size = _square_roi(rot.T @ ((lo + hi) / 2), hi[0] - lo[0], hi[1] - lo[1],
                                   angle, LM_ROI_SHIFT, LM_ROI_SCALE)  # fmt: skip
        refined, refined_presence = self._landmarks(image_rgb, centre, size, angle)
        if refined_presence >= PRESENCE_SCORE:
            pts, presence = refined, refined_presence
        if not np.all(np.isfinite(pts)):
            raise InferenceError("hand landmarker returned non-finite landmarks")
        return Hand(points=pts.astype(np.float32), presence=round(presence, 4))

    def detect(
        self, image_rgb: np.ndarray, face_box: tuple[float, float, float, float]
    ) -> list[Hand]:
        """Hands near the face (thread-safe wrapper of ``_detect``)."""
        with self._lock:
            return self._detect(image_rgb, face_box)

    def _detect(
        self, image_rgb: np.ndarray, face_box: tuple[float, float, float, float]
    ) -> list[Hand]:
        """Hands near the face: palm detection on face-centred squares of 1.5/2/3 face
        sizes (a hand on the face is small in a large region and cut off in a small one),
        duplicates merged by box overlap."""
        x0, y0, x1, y1 = face_box
        face = max(x1 - x0, y1 - y0, 8.0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hands: list[Hand] = []
        for factor in REGION_FACTORS:
            side = int(round(factor * face))
            region = (int(round(cx - side / 2)), int(round(cy - side / 2)), side)
            for palm in self._palms(image_rgb, region):
                hand = self._hand_from_palm(image_rgb, palm)
                if hand is None:
                    continue
                box = _points_box(hand.points)
                same = [
                    i for i, h in enumerate(hands) if _iou(box, _points_box(h.points)) > DEDUP_IOU
                ]
                if not same:
                    hands.append(hand)
                elif hand.presence > hands[same[0]].presence:
                    hands[same[0]] = hand
        return sorted(hands, key=lambda h: -h.presence)[:MAX_HANDS]


def _points_box(points: np.ndarray) -> np.ndarray:
    return np.concatenate([points.min(0), points.max(0)]).astype(np.float64)


def _capsule(mask: np.ndarray, a: np.ndarray, b: np.ndarray, width: float) -> None:
    radius = max(1, int(round(width / 2)))
    pa, pb = tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int))
    cv2.line(mask, pa, pb, 1, 2 * radius)
    cv2.circle(mask, pa, radius, 1, -1)  # round joints and fingertip
    cv2.circle(mask, pb, radius, 1, -1)


def hand_mask(hands: list[Hand], shape: tuple[int, int]) -> np.ndarray:
    """uint8 silhouette (0/1) of the hands: palm polygon + tapered finger capsules."""
    mask = np.zeros(shape, np.uint8)
    for hand in hands:
        pts = np.asarray(hand.points, np.float64)
        spacing = max(
            2.0,
            float(
                np.median([np.linalg.norm(pts[a] - pts[b]) for a, b in ((5, 9), (9, 13), (13, 17))])
            ),
        )
        grow = 2.0 * MASK_MARGIN * spacing
        one = np.zeros(shape, np.uint8)
        palm = cv2.convexHull(np.round(pts[list(PALM)]).astype(np.int32))
        cv2.fillConvexPoly(one, palm, 1)
        if grow >= 1:
            cv2.polylines(one, [palm], True, 1, max(1, int(round(grow))))
        for finger in FINGERS:
            widths = THUMB_WIDTHS if finger[0] == 1 else FINGER_WIDTHS
            for k, (a, b) in enumerate(zip(finger[:-1], finger[1:], strict=True)):
                _capsule(one, pts[a], pts[b], widths[k] * spacing + grow)
        size = max(1, int(round(GAP_CLOSE * spacing)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask |= np.asarray(cv2.morphologyEx(one, cv2.MORPH_CLOSE, kernel), np.uint8)
    return mask
