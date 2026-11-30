"""Temporal occluder detection (video): a running clean-face model in face coordinates.

Objects that pass over the face (a cup, a microphone, hair swinging, a hand the hand model
misses) are often labelled skin by the face parser, so the swap paints face over them.
In a video the target's face has been seen without the object a moment before: this
module keeps, per pixel of a canonical face crop (5-point similarity alignment), a running
mean and spread of the target's appearance and flags pixels that suddenly deviate.

* Stable skin (face hull minus grown eyes, brows and mouth) is tested normally. Eyes and
  the mouth move by themselves (blinks, speech): there a pixel is flagged only with a
  1.5x stronger deviation *and* when connected to an object found on the stable skin
  (hair or an object crossing an eye or the mouth), never on its own.
* A global LAB offset (median over the unflagged skin) is removed first, so lighting
  changes of the whole face are not flagged.
* Flags use hysteresis (``on``/``off`` thresholds), small specks are dropped, and the
  model is not updated under flagged pixels (it never learns the object).
* The lighting offset comes from the least-changed 40 % of the skin (bounded), so an object
  over most of the face does not become the reference. While more than half of the skin
  deviates the model stops learning; if that lasts (head turn, lighting cut) it restarts.
* The first ``warmup`` frames after a (re)start only learn.
* Flags expire: a pixel flagged for more than ``max_frames`` consecutive frames is learned
  again quickly (a passing object lasts seconds; a slowly growing region that stays flagged
  is a pose/lighting change, which must not keep the target's skin).

Limits: an object already present when the model starts is learned as face; static
occluders are absorbed over time only if they never deviate; expressions that change the
cheeks strongly (a broad smile) can flag skin (the target's own skin is then kept there).
"""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.analysis.alignment import align_face, apply_affine, arcface_template
from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106

SIZE = 128  # canonical crop (ArcFace 5-point template)
EYE_L, EYE_R = list(range(33, 43)), list(range(87, 97))
MOUTH = list(range(52, 72))
FEATURE_GROW = 0.12  # eyes/brows/mouth exclusion grown by this x inter-ocular distance
FOREHEAD_LIFT = 0.3
SIGMA_FLOOR = np.array([3.0, 2.0, 2.0], dtype=np.float32)  # LAB units (noise/compression)
LIGHTNESS_WEIGHT = 0.6  # shading changes more than chroma on skin
MIN_BLOB = 0.01  # flagged blobs smaller than this share of the skin area are dropped
MAX_FLAGGED = 0.5  # more than this share of the skin deviating -> model frozen (no learning)
MAX_FROZEN = 15  # ... and restarted when that lasts longer than this many frames (head turn)
LIGHT_QUANTILE = 40  # lighting offset from the least-changed 40 % of the skin
MAX_LIGHT = np.array([20.0, 6.0, 6.0], dtype=np.float32)  # plausible lighting offset (LAB)
EDGE_GROW = 2  # px (canonical) the flagged area is grown before feathering
FEATHER = 1.5  # px (canonical)
# Eyes/brows/mouth move by themselves: flagged only above this x threshold and only when
# connected to an object already found on the stable skin (hair or an object crossing
# them), never on their own (blinks, speech).
FEATURE_THRESHOLD = 1.5
EXPIRED_RATE = 0.3  # learning rate under flags older than max_frames


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _regions(points_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(stable skin, features) in the canonical crop: the face hull split into grown
    eyes/brows/mouth (features) and the rest (skin)."""
    pts = np.asarray(points_c, np.float64)
    chin = pts[JAW_CONTOUR_106[len(JAW_CONTOUR_106) // 2]]
    brow = pts[EYEBROWS_106].mean(axis=0)
    hull = np.vstack([pts[JAW_CONTOUR_106], pts[EYEBROWS_106] + (brow - chin) * FOREHEAD_LIFT])
    region = np.zeros((SIZE, SIZE), np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(np.round(hull).astype(np.int32)), 1)
    iod = float(np.linalg.norm(pts[38] - pts[88]))
    grow = max(1, int(round(FEATURE_GROW * iod)))
    holes = np.zeros_like(region)
    for group in (EYE_L, EYE_R, list(EYEBROWS_106), MOUTH):
        cv2.fillConvexPoly(holes, cv2.convexHull(np.round(pts[group]).astype(np.int32)), 1)
    holes = np.asarray(cv2.dilate(holes, np.ones((3, 3), np.uint8), iterations=grow), np.uint8)
    return (region > 0) & (holes == 0), (region > 0) & (holes > 0)


class TemporalOcclusion:
    def __init__(
        self,
        threshold: float,
        warmup: int,
        rate: float,
        hysteresis: float = 0.7,
        max_frames: int = 45,
    ) -> None:
        self.max_frames = int(max_frames)
        self.on = float(threshold)
        self.off = float(threshold) * hysteresis
        self.warmup = int(warmup)
        self.rate = float(rate)
        self._template = arcface_template(SIZE)
        self.reset()

    def reset(self) -> None:
        self._mean: np.ndarray | None = None
        self._var: np.ndarray | None = None
        self._seen = 0
        self._flags = np.zeros((SIZE, SIZE), bool)
        self._age = np.zeros((SIZE, SIZE), np.int32)  # consecutive frames each pixel is flagged
        self._frozen = 0

    def update(
        self, rgb: np.ndarray, five: np.ndarray, points106: np.ndarray, learn: bool = True
    ) -> tuple[np.ndarray | None, float]:
        """Return (soft occluder alpha in image coordinates or None, flagged skin share)."""
        aligned = align_face(rgb, five, self._template, SIZE)
        lab = _lab(aligned.crop)
        skin, features = _regions(apply_affine(aligned.forward, points106))
        valid = aligned.valid_mask > 0.5
        skin, features = skin & valid, features & valid
        if skin.sum() < 50:
            return None, 0.0
        if self._mean is None or self._var is None:
            self._mean, self._var = lab.copy(), np.zeros_like(lab)
            self._seen, self._flags = 1, np.zeros((SIZE, SIZE), bool)
            return None, 0.0
        diff = lab - self._mean
        # lighting: the least-changed skin pixels (an occluder over most of the face must not
        # become the reference), bounded to a plausible lighting change
        d = diff[skin]
        mag = np.abs(d).sum(axis=1)
        calm = d[mag <= np.percentile(mag, LIGHT_QUANTILE)]
        offset = np.clip(np.median(calm, axis=0), -MAX_LIGHT, MAX_LIGHT)
        resid = diff - offset
        scale = np.sqrt(np.maximum(self._var, SIGMA_FLOOR**2))
        z = resid / scale
        z[..., 0] *= LIGHTNESS_WEIGHT
        dist = cv2.GaussianBlur(np.sqrt((z * z).sum(-1)), (0, 0), 1.0)
        warming = self._seen < self.warmup
        flags = np.zeros((SIZE, SIZE), bool)
        if not warming:
            sticky = self._flags & (dist > self.off)
            flags = skin & ((dist > self.on) | sticky)
            feat = features & ((dist > FEATURE_THRESHOLD * self.on) | sticky)
            flags = (
                cv2.morphologyEx(flags.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                > 0
            )
            n, labels, stats, _ = cv2.connectedComponentsWithStats(
                flags.astype(np.uint8), connectivity=8
            )
            keep = np.zeros(n, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= MIN_BLOB * skin.sum()
            flags = keep[labels]
            if flags.any() and feat.any():  # extend skin objects across eyes/brows/mouth
                n, labels = cv2.connectedComponents((flags | feat).astype(np.uint8), connectivity=8)
                seeded = np.zeros(n, bool)
                seeded[np.unique(labels[flags])] = True
                seeded[0] = False
                flags = seeded[labels]
        share = float((flags & skin).sum()) / float(skin.sum())
        self._frozen = self._frozen + 1 if share > MAX_FLAGGED else 0
        if self._frozen > MAX_FROZEN:  # deviating for long: the model no longer fits the face
            self.reset()
            self._mean, self._var, self._seen = lab.copy(), np.zeros_like(lab), 1
            return None, share
        self._flags = flags
        self._age = np.where(flags, self._age + 1, 0)
        if learn and not self._frozen:
            face = skin | features
            base = 1.0 / (self._seen + 1) if warming else self.rate
            # flagged too long: not a passing object (head turn, light) -> learn it quickly
            expired = flags & (self._age > self.max_frames)
            rate = np.where(face & ~flags, base, np.where(expired, EXPIRED_RATE, 0.0))
            rate = rate.astype(np.float32)[..., None]
            self._mean = self._mean + rate * diff
            self._var = (1 - rate) * self._var + rate * resid**2
            self._seen += 1
        if not flags.any():
            return None, 0.0
        grown = cv2.dilate(flags.astype(np.float32), np.ones((2 * EDGE_GROW + 1,) * 2, np.float32))
        soft = np.clip(cv2.GaussianBlur(grown, (0, 0), FEATHER), 0.0, 1.0)
        h, w = rgb.shape[:2]
        alpha = cv2.warpAffine(soft, aligned.inverse, (w, h), flags=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32), share
