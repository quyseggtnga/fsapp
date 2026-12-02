"""Target face tracking with identity association.

* Detection frames (every ``detection_interval`` frames, after a scene cut or when the
  track is lost): the multi-scale detector runs and the target is re-associated by
  ArcFace similarity to the *target* reference embedding captured at first acquisition.
* Other frames: the 106-point landmark model re-estimates landmarks from the previous
  frame's box (~ms instead of ~hundreds of ms for detection).
* If no candidate matches the reference identity, the frame is left unchanged instead of
  swapping a different person.
* Occlusion (a hand, hair or an object over the face) often makes the detector miss the
  tracked face or the ArcFace similarity drop. A tracked face the detector misses keeps
  being followed by its landmarks for up to ``coast_frames`` frames, and a face lost
  shortly before (``reacquire_frames``) is taken back without an identity check when it is
  the only face at the same place. Neither applies after an identity rejection or a scene
  cut, so another person is never swapped by position alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from localfaceswap.analysis.landmarks import Landmark106Detector, landmarks_valid
from localfaceswap.config import SwapConfig, VideoConfig
from localfaceswap.core.selection import select_face
from localfaceswap.exceptions import FaceSelectionError
from localfaceswap.types import DetectedFace

# 106-point indices matching SCRFD's 5 points (left eye, right eye, nose, mouth L/R);
# measured on 30 FFHQ faces: mean error 4-6% of the inter-ocular distance.
FIVE_FROM_106 = [38, 88, 86, 52, 61]
MAX_IDENTITY_CANDIDATES = 3
# Re-detection without an ArcFace check: exactly one face overlaps the predicted box at
# least this much and no other face overlaps it at all (no crossing / ambiguity).
CONFIDENT_IOU = 0.5
# A face already rejected at (about) the same place is not re-embedded until the next
# scheduled detection.
REJECTED_IOU = 0.5


@dataclass
class TrackUpdate:
    face: DetectedFace | None
    points: np.ndarray | None
    detected: bool
    reacquired: bool
    event: str
    identity_similarity: float | None = None
    coast_age: int = 0  # frames since the detector lost the tracked face (0: not coasting)
    # detection frames: 106-point landmarks vs the detector's 5 points (inter-ocular units)
    landmark_error: float | None = None
    # the same agreement from the track's latest detection, carried through the tracked /
    # coasted frames until the next one (a track on hair or a hand stays suspect in between)
    track_landmark_error: float | None = None


def five_points(points106: np.ndarray) -> np.ndarray:
    return np.asarray(points106[FIVE_FROM_106], dtype=np.float32)


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _points_box(points: np.ndarray) -> tuple[float, float, float]:
    """(center_x, center_y, size) of the landmark bounding box."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    return float((lo[0] + hi[0]) / 2), float((lo[1] + hi[1]) / 2), float(max(hi - lo))


def _iod(points106: np.ndarray) -> float:
    five = five_points(points106)
    return float(np.linalg.norm(five[1] - five[0]))


class TargetTracker:
    def __init__(
        self,
        detect: Callable[[np.ndarray], list[DetectedFace]],
        embed: Callable[[np.ndarray, DetectedFace], np.ndarray],
        landmarker: Landmark106Detector,
        swap_config: SwapConfig,
        video_config: VideoConfig,
    ) -> None:
        self._detect = detect
        self._embed = embed
        self._landmarker = landmarker
        self._swap_cfg = swap_config
        self._video_cfg = video_config
        self.reference: np.ndarray | None = None  # target identity (in memory only)
        self.active = False
        self._points: np.ndarray | None = None
        self._box_model = (0.0, 0.0, 1.0)  # detector box relative to the landmark box
        self._confidence = 0.0
        self._agreement: float | None = None  # landmark agreement at the latest detection
        self._last_detection = -(10**9)
        self._rejected: list[tuple[int, int, int, int]] = []
        self._rejected_at = -(10**9)
        self._now = 0
        self._coast_since: int | None = None  # first frame the detector missed the track
        self._lost_points: np.ndarray | None = None  # last landmarks of a lost track
        self._lost_at = -(10**9)

    def reset(self, scene_cut: bool = False) -> None:
        """Drop the spatial track; the target identity is kept.

        The last position is remembered for spatial re-acquisition (``reacquire_frames``).
        On a scene cut it is forgotten and the cache of rejected faces is cleared as well.
        """
        if self._points is not None and not scene_cut:
            self._lost_points, self._lost_at = self._points, self._now
        self.active = False
        self._points = None
        self._coast_since = None
        if scene_cut:
            self._rejected = []
            self._rejected_at = -(10**9)
            self._forget_lost()

    def _forget_lost(self) -> None:
        self._lost_points = None
        self._lost_at = -(10**9)

    def update(self, rgb: np.ndarray, index: int, force_detect: bool = False) -> TrackUpdate:
        self._now = index
        due = index - self._last_detection >= self._video_cfg.detection_interval
        if self.active and not force_detect and not due:
            tracked = self._track(rgb)
            if tracked is not None:
                if self._coast_since is not None:  # between misses of an ongoing coast
                    tracked.coast_age = index - self._coast_since + 1
                return tracked
        return self._detect_and_associate(rgb, index)

    # ------------------------------------------------------------------ internals
    def _box_from_points(self, points: np.ndarray) -> tuple[int, int, int, int]:
        cx, cy, size = _points_box(points)
        ox, oy, ratio = self._box_model
        bcx, bcy, half = cx + ox * size, cy + oy * size, ratio * size / 2
        return int(bcx - half), int(bcy - half), int(bcx + half), int(bcy + half)

    def _face(self, points: np.ndarray, bbox: tuple[int, int, int, int]) -> DetectedFace:
        return DetectedFace(bbox=bbox, landmarks=five_points(points), confidence=self._confidence)

    def _track(self, rgb: np.ndarray) -> TrackUpdate | None:
        assert self._points is not None
        box = self._box_from_points(self._points)
        probe = DetectedFace(bbox=box, landmarks=five_points(self._points), confidence=1.0)
        points = self._landmarker.estimate(rgb, probe)
        jump = float(np.abs(points - self._points).mean()) / max(_iod(self._points), 1e-6)
        face = self._face(points, self._box_from_points(points))
        if jump > self._video_cfg.max_landmark_jump or not landmarks_valid(face):
            return None  # fall back to detection on this frame
        self._points = points
        return TrackUpdate(face, points, detected=False, reacquired=False, event="tracked",
                           track_landmark_error=self._agreement)  # fmt: skip

    def _coast(self, rgb: np.ndarray, index: int) -> TrackUpdate | None:
        """The detector missed the tracked face (typically occluded): keep following its
        landmarks for at most ``coast_frames`` frames (jump/validity checks still apply)."""
        if self._coast_since is None:
            self._coast_since = index
        if index - self._coast_since > self._video_cfg.coast_frames:
            return None
        tracked = self._track(rgb)
        if tracked is None:
            return None
        return TrackUpdate(tracked.face, tracked.points, detected=True, reacquired=False,
                           event="coasted", coast_age=index - self._coast_since + 1,
                           track_landmark_error=tracked.track_landmark_error)  # fmt: skip

    @staticmethod
    def _unambiguous(
        candidates: list[DetectedFace], predicted: tuple[int, int, int, int]
    ) -> DetectedFace | None:
        """The only face overlapping ``predicted`` (IoU >= CONFIDENT_IOU, others 0)."""
        overlaps = sorted(((_iou(f.bbox, predicted), i) for i, f in enumerate(candidates)),
                          reverse=True)  # fmt: skip
        if overlaps[0][0] >= CONFIDENT_IOU and all(o == 0.0 for o, _ in overlaps[1:]):
            return candidates[overlaps[0][1]]
        return None

    def _detect_and_associate(self, rgb: np.ndarray, index: int) -> TrackUpdate:
        self._last_detection = index
        was_active = self.active
        faces = self._detect(rgb)
        if not faces:
            if was_active and self._points is not None and self._video_cfg.coast_frames > 0:
                coasted = self._coast(rgb, index)
                if coasted is not None:
                    return coasted
            self.reset()
            return TrackUpdate(None, None, detected=True, reacquired=False, event="no_face")
        similarity: float | None = None
        if self.reference is None:
            try:
                _, chosen = select_face(
                    faces,
                    mode=self._swap_cfg.face_selection,
                    index=self._swap_cfg.target_face_index,
                    image_hw=rgb.shape[:2],
                    role="target",
                )
            except FaceSelectionError:
                return TrackUpdate(
                    None, None, detected=True, reacquired=False, event="selection_pending"
                )
            self.reference = self._embed(rgb, chosen)
            event = "acquired"
        else:
            candidates = list(faces)
            match: DetectedFace | None = None
            spatial = False
            if was_active and self._points is not None:
                predicted = self._box_from_points(self._points)
                candidates.sort(key=lambda f: -_iou(f.bbox, predicted))
                match = self._unambiguous(candidates, predicted)  # continuation of the track
            elif (
                self._lost_points is not None
                and index - self._lost_at <= self._video_cfg.reacquire_frames
            ):
                # lost a moment ago (e.g. hidden by a hand): the only face at the same
                # place is taken back without ArcFace (occluded faces embed poorly)
                predicted = self._box_from_points(self._lost_points)
                candidates.sort(key=lambda f: -_iou(f.bbox, predicted))
                match = self._unambiguous(candidates, predicted)
                spatial = match is not None
            if match is None:
                recent = index - self._rejected_at < self._video_cfg.detection_interval
                for face in candidates[:MAX_IDENTITY_CANDIDATES]:
                    if recent and any(_iou(face.bbox, r) >= REJECTED_IOU for r in self._rejected):
                        continue
                    sim = float(np.dot(self.reference, self._embed(rgb, face)))
                    if sim >= self._video_cfg.identity_threshold:
                        match, similarity = face, sim
                        break
            if match is None:
                if not (index - self._rejected_at < self._video_cfg.detection_interval):
                    self._rejected_at = index
                self._rejected = [f.bbox for f in candidates]
                self.reset()
                self._forget_lost()  # never re-acquire by position after a rejection
                return TrackUpdate(
                    None, None, detected=True, reacquired=False, event="identity_rejected"
                )
            chosen = match
            event = (
                "redetected"
                if was_active
                else ("reacquired_by_position" if spatial else "reacquired")
            )
        return self._accept(rgb, chosen, event, was_active, similarity)

    def continue_through_cut(self, rgb: np.ndarray, index: int) -> TrackUpdate | None:
        """A scene-cut candidate that is not a cut for the target (a lighting flash, a fast
        exposure change): the tracked face is still the only face at its predicted place
        and ArcFace confirms the identity. Returns the continued track, else None (the
        caller then treats the frame as a real cut)."""
        if not self.active or self._points is None or self.reference is None:
            return None
        self._now = index
        self._last_detection = index
        faces = self._detect(rgb)
        if not faces:
            return None
        predicted = self._box_from_points(self._points)
        match = self._unambiguous(sorted(faces, key=lambda f: -_iou(f.bbox, predicted)),
                                  predicted)  # fmt: skip
        if match is None:
            return None
        similarity = float(np.dot(self.reference, self._embed(rgb, match)))
        if similarity < self._video_cfg.identity_threshold:
            return None
        return self._accept(rgb, match, "cut_ignored", True, similarity)

    def _accept(
        self,
        rgb: np.ndarray,
        chosen: DetectedFace,
        event: str,
        was_active: bool,
        similarity: float | None,
    ) -> TrackUpdate:
        """Make ``chosen`` the tracked face (landmarks, box model, state)."""
        points = self._landmarker.estimate(rgb, chosen)
        agreement = float(
            np.linalg.norm(five_points(points) - chosen.landmarks, axis=1).mean()
        ) / max(_iod(points), 1e-6)
        pcx, pcy, psize = _points_box(points)
        dcx = (chosen.bbox[0] + chosen.bbox[2]) / 2
        dcy = (chosen.bbox[1] + chosen.bbox[3]) / 2
        dsize = max(chosen.width, chosen.height)
        psize = max(psize, 1e-6)
        self._box_model = ((dcx - pcx) / psize, (dcy - pcy) / psize, dsize / psize)
        self._confidence = chosen.confidence
        self._agreement = agreement
        self._points = points
        self.active = True
        self._coast_since = None
        self._forget_lost()
        return TrackUpdate(
            self._face(points, chosen.bbox),
            points,
            detected=True,
            reacquired=not was_active,
            event=event,
            identity_similarity=similarity,
            landmark_error=agreement,
            track_landmark_error=agreement,
        )
