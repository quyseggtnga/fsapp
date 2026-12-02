"""Image swap orchestration.

validate -> load/orient -> detect/select -> encode source identity -> align target ->
swap inference -> mask -> color correction -> inverse warp/composite -> validate.
The pipeline never mutates caller arrays and only modifies the face ROI.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from localfaceswap.analysis.alignment import affine_scale, align_face, apply_affine
from localfaceswap.analysis.detection import ScrfdDetector
from localfaceswap.analysis.embedding import ArcFaceEncoder
from localfaceswap.analysis.face_mesh import FaceMesh3D
from localfaceswap.analysis.glasses_identity import GlassesIdentityCorrector
from localfaceswap.analysis.hands import HandLandmarker, hand_mask
from localfaceswap.analysis.landmarks import (
    EYEBROWS_106,
    INNER_MOUTH_106,
    JAW_CONTOUR_106,
    Landmark106Detector,
    mouth_open_ratio,
    quality_flags,
)
from localfaceswap.analysis.parsing import (
    LIP_CLASSES,
    FaceParser,
    class_map,
    skin_map,
)
from localfaceswap.analysis.source_prep import clean_source
from localfaceswap.backends.base import FaceSwapBackend
from localfaceswap.config import SwapConfig
from localfaceswap.core.selection import select_face, sort_faces
from localfaceswap.exceptions import ConfigError, InferenceError
from localfaceswap.io.images import write_image_atomic
from localfaceswap.processing.blending import AlphaComposer, warped_roi
from localfaceswap.processing.colors import match_color_lab, match_color_local
from localfaceswap.processing.eyes import fit_eye_contours
from localfaceswap.processing.face_shape import (
    FaceShape,
    describe_shape,
    target_contour,
    warp_contour,
    warp_points,
    yaw_proxy,
)
from localfaceswap.processing.inpaint import membrane_fill
from localfaceswap.processing.lip_color import match_lip_color
from localfaceswap.processing.masks import generate_mask, landmark_mask
from localfaceswap.processing.mouth import MIN_INNER_RATIO, fit_mouth_contour, mouth_keep_mask
from localfaceswap.processing.quality import validate_output
from localfaceswap.processing.restoration import FaceRestorer
from localfaceswap.processing.shape3d import shape_transfer
from localfaceswap.processing.skin import guard_mask, local_color_weights, outward_gate
from localfaceswap.processing.texture import transfer_skin_texture
from localfaceswap.types import DetectedFace

logger = logging.getLogger(__name__)

# share of the source face labelled as glasses above which the identity is corrected
GLASSES_GATE = 0.02


def needs_landmarks(config: SwapConfig) -> bool:
    return config.source_cleanup != "off" or (
        config.mask_mode == "landmark"
        or config.mouth_mask
        or config.enhancement
        or config.face_shape_morph > 0
        or config.eye_refine > 0
        or config.mouth_refine > 0
    )


def needs_face_mesh(config: SwapConfig) -> bool:
    return config.face_shape_mode == "3d" and config.face_shape_morph > 0


def needs_parser(config: SwapConfig) -> bool:
    return (
        config.occlusion_mask
        or config.edge_guard == "parsing"
        or config.source_cleanup != "off"
        or config.lip_color_match > 0
        or config.mouth_content
        or config.skin_texture > 0
    )


class StageTimer:
    """Accumulates per-stage wall time in milliseconds (recorded even on failure)."""

    def __init__(self) -> None:
        self.timings: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.timings[name] = round(self.timings.get(name, 0.0) + elapsed, 3)


@dataclass
class SourceIdentity:
    """Source identity prepared for a specific backend (kept in memory only)."""

    latent: np.ndarray = field(repr=False)
    embedding: np.ndarray = field(repr=False)
    face_index: int
    face_bbox: tuple[int, int, int, int]
    confidence: float
    num_faces: int
    warnings: list[str]
    shape: FaceShape | None = field(default=None, repr=False)
    cleanup: dict[str, Any] | None = None
    mesh: np.ndarray | None = field(default=None, repr=False)  # 478 x 3 (face_shape_mode 3d)


@dataclass
class TargetSwap:
    image: np.ndarray
    metadata: dict[str, Any]


@dataclass
class FaceHints:
    """Optional per-face inputs from callers that keep temporal state (video).

    ``points106``: (smoothed) 106-point landmarks to use instead of re-estimating.
    ``mouth_open``: mouth-protection decision (e.g. with hysteresis) overriding the threshold.
    ``color_filter``: maps per-frame (std_ratio, mean_shift) to the applied values.
    """

    points106: np.ndarray | None = None
    mouth_open: bool | None = None
    enhance: bool | None = None  # override config.enhancement (video default: off)
    reshape: bool | None = None  # override face_shape_morph > 0 (video default: off)
    color_filter: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None
    strength: float = 1.0  # video swap gate: 1 = full swap, <1 = mixed with the original
    # video temporal occluders: soft mask (image size) of pixels kept from the target
    occluder_alpha: np.ndarray | None = None
    # video: (face mask, target crop, forward affine) -> temporally consistent face mask
    mask_filter: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None


# Hands kept from the target only when they come within this share of the face size of
# the face box; edge feather sigma as a share of the face size.
# 3D shape transfer: mesh presence needed, and yaw-proxy fade (the mesh holds further than
# the 2D contour morph, which fades out at 0.6).
MESH_PRESENCE = 0.5
MESH_YAW_START = 0.9
MESH_YAW_END = 1.2
# Skin texture transfer: only for faces upscaled more than this from the swap crop; the
# replaced band reaches 0.35 crop px (in image px), at most 3 px (pores, not features).
SKIN_TEXTURE_MIN_UPSCALE = 2.0
SKIN_TEXTURE_SIGMA = 0.35
SKIN_TEXTURE_MAX_SIGMA = 3.0
SKIN_TEXTURE_CLASSES = (1, 10)  # parser skin, nose
HAND_FACE_MARGIN = 0.1
HAND_FEATHER = 0.004
HAND_FILL_THRESHOLD = 0.1  # crop pixels counted as hand for the pre-swap fill


def _hole_in_crop(alpha: np.ndarray, forward: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Image-space keep mask -> boolean hole in the aligned crop."""
    size = shape[1], shape[0]
    return (
        np.asarray(cv2.warpAffine(alpha, forward, size, flags=cv2.INTER_LINEAR))
        > HAND_FILL_THRESHOLD
    )


def _fill_crop(crop: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Aligned crop with ``hole`` filled from the surrounding face (membrane fill)."""
    if not hole.any() or hole.all():
        return crop
    grown = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    filled = membrane_fill(crop, grown)
    return np.clip(filled + 0.5, 0, 255).astype(np.uint8)


def _remove_hands(crop: np.ndarray, hand_alpha: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Aligned crop with the hand pixels filled from the surrounding face (membrane fill)."""
    return _fill_crop(crop, _hole_in_crop(hand_alpha, forward, crop.shape))


def _mix(
    original: np.ndarray, swapped: np.ndarray, strength: float, roi: tuple[int, int, int, int]
) -> np.ndarray:
    """original + strength * (swapped - original), inside ``roi`` (the only changed area)."""
    x0, y0, x1, y1 = roi
    out = swapped.copy()
    a, b = original[y0:y1, x0:x1].astype(np.float32), swapped[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(a + float(strength) * (b - a) + 0.5, 0, 255).astype(np.uint8)
    return out


def _box4(bbox: Any) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return x0, y0, x1, y1


# Colour statistics: parser skin/nose, eroded by this share of the crop (no edge pixels
# of eyes, brows, lips, nostrils or hair); used when enough pixels remain.
STATS_SKIN_CLASSES = (1, 10)
STATS_SKIN_ERODE = 0.02
STATS_SKIN_MIN_SHARE = 0.05


def _skin_statistics_mask(
    labels: np.ndarray, crop_size: int, hole: np.ndarray
) -> np.ndarray | None:
    skin = class_map(labels, STATS_SKIN_CLASSES, (crop_size, crop_size), sigma=0) > 0.5
    radius = max(1, int(round(STATS_SKIN_ERODE * crop_size)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    skin = (cv2.erode(skin.astype(np.uint8), kernel) > 0) & ~hole
    if skin.mean() < STATS_SKIN_MIN_SHARE:
        return None
    return skin.astype(np.float32)


def _union(
    roi: tuple[int, int, int, int], other: tuple[int, int, int, int] | None
) -> tuple[int, int, int, int]:
    if other is None:
        return roi
    return (
        min(roi[0], other[0]),
        min(roi[1], other[1]),
        max(roi[2], other[2]),
        max(roi[3], other[3]),
    )


def _keep_target(result: np.ndarray, target: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Paste ``target`` back where ``alpha`` > 0 (bounding box only)."""
    ys, xs = np.nonzero(alpha > 1e-3)
    if ys.size == 0:
        return result
    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    a = alpha[y0:y1, x0:x1, None]
    out = result.copy()
    mixed = target[y0:y1, x0:x1] * a + result[y0:y1, x0:x1] * (1.0 - a)
    out[y0:y1, x0:x1] = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return out


class SwapPipeline:
    """Holds the loaded components; reused across calls (sessions created once)."""

    def __init__(
        self,
        config: SwapConfig,
        detector: ScrfdDetector,
        encoder: ArcFaceEncoder,
        backend: FaceSwapBackend,
        landmarker: Landmark106Detector | None = None,
        parser: FaceParser | None = None,
        restorer: FaceRestorer | None = None,
        glasses: GlassesIdentityCorrector | None = None,
        hands: HandLandmarker | None = None,
        mesh: FaceMesh3D | None = None,
    ) -> None:
        if needs_landmarks(config) and landmarker is None:
            raise ConfigError("landmark mask / mouth mask require the 106-point landmark model")
        if needs_parser(config) and parser is None:
            raise ConfigError(
                "occlusion_mask / edge_guard=parsing / source_cleanup / lip_color_match /"
                " mouth_content require the face parser"
            )
        if config.glasses_correction > 0:
            if config.source_cleanup == "off":
                raise ConfigError("glasses_correction needs source_cleanup 'analyze' or 'fill'")
            if glasses is None:
                raise ConfigError("glasses_correction requires the glasses basis asset")
        if config.hand_protection and hands is None:
            raise ConfigError("hand_protection requires the mediapipe_hand_landmarker model")
        self.hands = hands
        if needs_face_mesh(config) and mesh is None:
            raise ConfigError("face_shape_mode 3d requires the mediapipe_face_landmarker model")
        self.mesh = mesh
        self.config = config
        self.glasses = glasses
        self.detector = detector
        self.encoder = encoder
        self.backend = backend
        self.landmarker = landmarker
        self.parser = parser
        self.restorer = restorer
        self.composer = AlphaComposer(
            two_band=config.blend_mode == "two_band", detail_transfer=config.detail_transfer
        )
        self._static_masks: dict[int, np.ndarray] = {}
        self._debug_counter = 0

    def _static_mask(self, crop_size: int) -> np.ndarray:
        if crop_size not in self._static_masks:
            self._static_masks[crop_size] = generate_mask(
                self.config.mask_mode, crop_size, self.config.feather_strength
            )
        return self._static_masks[crop_size]

    def boost_factor(self, face: DetectedFace) -> int:
        """Pixel-boost factor (1, 2 or 4) for this face."""
        native = self.backend.crop_size
        setting = self.config.swap_resolution
        if setting == "auto":
            return 2 if min(face.width, face.height) > 2 * native else 1
        return max(1, int(setting) // native)

    def _morph_gate(
        self, image: np.ndarray, face: DetectedFace, points: np.ndarray, timer: StageTimer
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray] | None:
        """Outward-move gate: colour skin model, plus BiSeNet skin/neck classes in
        ``parsing`` mode (only computed when some point still wants to move outward)."""
        mode = self.config.edge_guard
        if mode == "off":
            return None
        colour_gate = outward_gate(image, points)
        if mode != "parsing" or self.parser is None:
            return colour_gate
        parser = self.parser
        center = np.asarray(points, dtype=np.float64)[JAW_CONTOUR_106].mean(axis=0)
        size = self.backend.crop_size

        def gate(start: np.ndarray, end: np.ndarray) -> np.ndarray:
            factors = colour_gate(start, end) if colour_gate is not None else np.ones(len(start))
            move = end - start
            outward = (np.einsum("ij,ij->i", move, start - center) > 0) & (factors > 0.05)
            outward &= np.linalg.norm(move, axis=1) >= 0.5
            if not outward.any():
                return factors
            with timer.stage("face_parsing"):
                pre = align_face(image, face.landmarks, self.backend.alignment_template(), size)
                skin = skin_map(parser.labels(pre.crop), (size, size))
            steps = np.array([0.25, 0.5, 0.75, 1.0, 1.25])
            for i in np.flatnonzero(outward):
                path = start[i] + move[i] * steps[:, None]
                crop_pts = np.clip(np.round(apply_affine(pre.forward, path)), 0, size - 1)
                ys, xs = crop_pts[:, 1].astype(int), crop_pts[:, 0].astype(int)
                factors[i] = min(float(factors[i]), float(skin[ys, xs].min()))
            return factors

        return gate

    def _confidence_flags(self, face: DetectedFace, role: str) -> list[str]:
        """Faces found only through the detection fallback threshold (often occluded)."""
        low = face.confidence < self.config.detection_threshold
        return [f"{role}_face_low_confidence"] if low else []

    def run_swap(self, latent: np.ndarray, crop: np.ndarray, factor: int) -> np.ndarray:
        """Swap at native size, or as ``factor**2`` interleaved native sub-crops."""
        if factor == 1:
            return self.backend.swap(latent, crop)
        out = np.empty_like(crop)
        for i in range(factor):
            for j in range(factor):
                sub = np.ascontiguousarray(crop[i::factor, j::factor])
                out[i::factor, j::factor] = self.backend.swap(latent, sub)
        return out

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        return sort_faces(self.detector.detect(image_rgb))

    def extract_identity(self, source_rgb: np.ndarray, timer: StageTimer) -> SourceIdentity:
        cfg = self.config
        with timer.stage("source_detection"):
            faces = self.detect(source_rgb)
            idx, face = select_face(
                faces,
                mode=cfg.face_selection,
                index=cfg.source_face_index,
                image_hw=source_rgb.shape[:2],
                role="source",
            )
        points = None
        if self.landmarker is not None and (
            cfg.face_shape_morph > 0 or cfg.source_cleanup != "off"
        ):
            with timer.stage("source_landmarks"):
                points = self.landmarker.estimate(source_rgb, face)
        prep = None
        warnings = quality_flags(face, "source") + self._confidence_flags(face, "source")
        if cfg.source_cleanup != "off" and self.parser is not None and points is not None:
            with timer.stage("source_cleanup"):
                prep = clean_source(
                    source_rgb, face, points, self.parser, fill=cfg.source_cleanup == "fill"
                )
            warnings += prep.warnings
        with timer.stage("identity_extraction"):
            if prep is not None and prep.modified:
                embedding = self.encoder.encode_aligned(prep.embedding_crop())
            else:
                embedding = self.encoder.encode(source_rgb, face)
            glasses_info = None
            if (
                self.glasses is not None
                and cfg.glasses_correction > 0
                and prep is not None
                and prep.classes.get("glasses", 0.0) >= GLASSES_GATE
            ):
                embedding, glasses_info = self.glasses.correct(embedding, cfg.glasses_correction)
            latent = self.backend.prepare_identity(embedding)
        shape = None
        if cfg.face_shape_morph > 0 and points is not None:
            shape = describe_shape(points, face.landmarks)
            if prep is not None:
                shape = replace(shape, reliability=prep.contour_reliability)
        source_mesh = None
        if self.mesh is not None and cfg.face_shape_morph > 0:
            with timer.stage("face_mesh"):
                mesh_pts, presence = self.mesh.estimate(
                    source_rgb, face.landmarks, _box4(face.bbox)
                )
            if presence >= MESH_PRESENCE and (prep is None or prep.contour_reliability >= 0.5):
                source_mesh = mesh_pts
        return SourceIdentity(
            latent=latent,
            embedding=embedding,
            face_index=idx,
            face_bbox=face.bbox,
            confidence=round(face.confidence, 4),
            num_faces=len(faces),
            warnings=warnings,
            shape=shape,
            mesh=source_mesh,
            cleanup=None
            if prep is None
            else {
                "mode": cfg.source_cleanup,
                "occluded_fraction": round(prep.occluded_fraction, 4),
                "filled_fraction": round(prep.filled_fraction, 4),
                "contour_reliability": round(prep.contour_reliability, 3),
                "classes": prep.classes,
                **({"glasses_correction": glasses_info} if glasses_info else {}),
            },
        )

    def swap_target(
        self, identity: SourceIdentity, target_rgb: np.ndarray, timer: StageTimer
    ) -> TargetSwap:
        cfg = self.config
        with timer.stage("target_detection"):
            faces = self.detect(target_rgb)
            idx, face = select_face(
                faces,
                mode=cfg.face_selection,
                index=cfg.target_face_index,
                image_hw=target_rgb.shape[:2],
                role="target",
            )
        swap = self.swap_face(identity, target_rgb, face, timer)
        swap.metadata.update(
            {
                "target_face_index": idx,
                "target_num_faces": len(faces),
                "target_face_bbox": list(face.bbox),
                "target_face_confidence": round(face.confidence, 4),
            }
        )
        return swap

    def swap_face(
        self,
        identity: SourceIdentity,
        target_rgb: np.ndarray,
        face: DetectedFace,
        timer: StageTimer,
        hints: FaceHints | None = None,
    ) -> TargetSwap:
        """Swap one already-selected face (shared by image and video paths)."""
        cfg = self.config
        backend = self.backend
        hints = hints or FaceHints()
        points = hints.points106
        if points is None and self.landmarker is not None and needs_landmarks(cfg):
            with timer.stage("landmarks"):
                points = self.landmarker.estimate(target_rgb, face)
        original_target = target_rgb
        shape_info: dict[str, Any] = {}
        morph_roi: tuple[int, int, int, int] | None = None
        reshape = hints.reshape if hints.reshape is not None else cfg.face_shape_morph > 0
        hand_alpha, hand_info = self._hands(original_target, face, timer)
        if hints.occluder_alpha is not None:  # hands and temporal occluders share one path
            hand_alpha = (
                hints.occluder_alpha
                if hand_alpha is None
                else np.maximum(hand_alpha, hints.occluder_alpha)
            )
        if hand_alpha is not None and reshape:
            reshape = False  # the jaw morph would drag fingers lying on the face
            hand_info["morph_skipped"] = True
        if reshape and cfg.face_shape_mode == "3d" and points is not None:
            if identity.mesh is not None and self.mesh is not None:
                with timer.stage("face_shape_morph"):
                    target_rgb, morph_roi, shape_info, points = self._morph_3d(
                        target_rgb, face, points, identity.mesh, timer
                    )
            else:
                shape_info = {"strength": 0.0, "reason": "no source mesh"}
        elif reshape and identity.shape is not None and points is not None:
            with timer.stage("face_shape_morph"):
                desired, shape_info = target_contour(
                    points,
                    face.landmarks,
                    identity.shape,
                    cfg.face_shape_morph,
                    cfg.face_shape_max_shift,
                    gate=self._morph_gate(target_rgb, face, points, timer),
                )
                if shape_info["strength"] > 0 and shape_info["max_shift_px"] >= 0.5:
                    target_rgb, morph_roi = warp_contour(target_rgb, points, desired)
                    points = points.copy()
                    points[JAW_CONTOUR_106] = desired
        factor = self.boost_factor(face)
        crop_size = backend.crop_size * factor
        with timer.stage("alignment"):
            aligned = align_face(
                target_rgb, face.landmarks, backend.alignment_template() * factor, crop_size
            )
        labels = None
        if self.parser is not None and (
            cfg.occlusion_mask
            or cfg.edge_guard == "parsing"
            or cfg.mouth_content
            or cfg.skin_texture > 0
        ):
            with timer.stage("face_parsing"):
                labels = self.parser.labels(aligned.crop)
        mouth_keep = mouth_fill = None
        mouth_info: dict[str, float] = {}
        if cfg.mouth_content and labels is not None and points is not None:
            with timer.stage("mouth_content"):
                mouth_keep, mouth_fill, mouth_info = mouth_keep_mask(
                    labels,
                    apply_affine(aligned.forward, points),
                    crop_size,
                    # fitted lips line up with the target's teeth, even a thin row of them
                    min_inner_ratio=0.0 if cfg.mouth_refine > 0 else MIN_INNER_RATIO,
                )
        with timer.stage("swap_inference"):
            passes = cfg.swap_passes
            # hands / mouth content are filled in before the swap (InSwapper would render a
            # blurred copy or closed lips over them); the real pixels are pasted back at the end
            reference = aligned.crop
            hole = np.zeros(aligned.crop.shape[:2], bool)
            if hand_alpha is not None:
                hole |= _hole_in_crop(hand_alpha, aligned.forward, aligned.crop.shape)
            if mouth_fill is not None:
                hole |= mouth_fill
            if hole.any():
                reference = _fill_crop(aligned.crop, hole)
            swapped = reference
            for _ in range(passes):  # pass 2 re-swaps the swapped crop (stronger identity)
                swapped = self.run_swap(identity.latent, swapped, factor)
            if swapped.shape != aligned.crop.shape or swapped.dtype != np.uint8:
                raise InferenceError("backend returned a crop with unexpected shape/dtype")
        protect: list[np.ndarray] = []
        mask_info: dict[str, Any] = {
            "mode": cfg.mask_mode,
            "swap_resolution": crop_size,
            "swap_passes": passes,
        }
        with timer.stage("mask_generation"):
            if cfg.mask_mode != "landmark":
                mask = self._static_mask(crop_size)
            else:
                assert points is not None
                mask = landmark_mask(
                    apply_affine(aligned.forward, points),
                    JAW_CONTOUR_106,
                    EYEBROWS_106,
                    crop_size,
                    cfg.feather_strength,
                )
            stats_base = mask  # colour statistics use the unguarded face mask
            if cfg.edge_guard != "off" and points is not None:
                parsed = None
                if cfg.edge_guard == "parsing" and labels is not None:
                    parsed = skin_map(labels, aligned.crop.shape[:2][::-1])
                mask = guard_mask(
                    mask,
                    aligned.crop,
                    apply_affine(aligned.forward, points),
                    cfg.feather_strength,
                    parsed,
                )
                mask_info["edge_guard"] = cfg.edge_guard
            if cfg.mouth_mask and points is not None:
                ratio = mouth_open_ratio(points)
                mask_info["mouth_open_ratio"] = round(ratio, 4)
                mask_info["mouth_protected"] = (
                    hints.mouth_open
                    if hints.mouth_open is not None
                    else ratio > cfg.mouth_open_threshold
                )
                if mask_info["mouth_protected"]:
                    protect.append(points[INNER_MOUTH_106])
        if self.parser is not None and cfg.occlusion_mask:
            with timer.stage("occlusion_mask"):
                mask = mask * self.parser.replaceable_mask(aligned.crop, labels)
            mask_info["occlusion_mask"] = True
        if hints.mask_filter is not None:
            with timer.stage("mask_temporal"):
                mask = hints.mask_filter(mask, aligned.crop, aligned.forward)
        color_params: dict[str, Any] = {}
        if cfg.color_matching:
            with timer.stage("color_matching"):
                weights = None
                # local transfer needs landmarks; video keeps the temporally smoothed global mode
                if cfg.color_mode == "local" and points is not None and hints.color_filter is None:
                    weights = local_color_weights(
                        swapped, reference, apply_affine(aligned.forward, points)
                    )
                if weights is not None:
                    swapped, color_params = match_color_local(
                        swapped,
                        reference,
                        weights[0] * aligned.valid_mask,
                        weights[1] * aligned.valid_mask,
                    )
                else:
                    stats_mask = stats_base * aligned.valid_mask
                    if labels is not None:  # skin only: no eyes, brows, lips, teeth, hair
                        skin_only = _skin_statistics_mask(labels, crop_size, hole)
                        if skin_only is not None:
                            stats_mask = stats_mask * skin_only
                    swapped, color_params = match_color_lab(
                        swapped, reference, stats_mask, params_filter=hints.color_filter
                    )
        if self.parser is not None and cfg.lip_color_match > 0:
            with timer.stage("lip_color"):
                swapped, mask_info["lip_color"] = self._lip_color(
                    swapped, aligned.crop, aligned.valid_mask, labels
                )
        with timer.stage("blending"):
            result = self.composer.compose(
                target_rgb, swapped, aligned.inverse, mask, protect=protect
            )
        roi = warped_roi(aligned.inverse, crop_size, target_rgb.shape[:2])
        enhance = hints.enhance if hints.enhance is not None else cfg.enhancement
        upscale = 1.0 / max(affine_scale(aligned.forward), 1e-6)
        mask_info["upscale"] = round(upscale, 3)
        if (
            enhance
            and self.restorer is not None
            and points is not None
            and upscale > cfg.enhancement_min_upscale
        ):
            with timer.stage("enhancement"):
                result, enh_roi = self.restorer.apply(
                    result,
                    face,
                    points,
                    cfg.feather_strength,
                    protect,
                    guard=cfg.edge_guard != "off",
                )
            roi = (
                min(roi[0], enh_roi[0]),
                min(roi[1], enh_roi[1]),
                max(roi[2], enh_roi[2]),
                max(roi[3], enh_roi[3]),
            )
            mask_info["enhancement"] = cfg.enhancement_model
        refine = cfg.eye_refine > 0 or cfg.mouth_refine > 0
        if refine and points is not None and self.landmarker is not None:
            with timer.stage("landmark_refine"):
                result_points = self.landmarker.estimate(result, face)
            if cfg.eye_refine > 0:
                with timer.stage("eye_refine"):
                    result, eye_roi, eye_info = fit_eye_contours(
                        result, result_points, points, cfg.eye_refine
                    )
                roi = _union(roi, eye_roi)
                mask_info["eye_refine"] = eye_info
            if cfg.mouth_refine > 0:
                with timer.stage("mouth_refine"):
                    result, lip_roi, lip_info = fit_mouth_contour(
                        result, result_points, points, cfg.mouth_refine
                    )
                roi = _union(roi, lip_roi)
                mask_info["mouth_refine"] = lip_info
        if cfg.skin_texture > 0 and labels is not None and upscale > SKIN_TEXTURE_MIN_UPSCALE:
            with timer.stage("skin_texture"):
                skin = class_map(labels, SKIN_TEXTURE_CLASSES, (crop_size, crop_size)) * mask
                h, w = target_rgb.shape[:2]
                skin_img = cv2.warpAffine(skin, aligned.inverse, (w, h), flags=cv2.INTER_LINEAR)
                sigma = float(np.clip(SKIN_TEXTURE_SIGMA * upscale, 1.0, SKIN_TEXTURE_MAX_SIGMA))
                result = transfer_skin_texture(
                    result, target_rgb, skin_img, sigma, cfg.skin_texture
                )
            mask_info["skin_texture"] = {"strength": cfg.skin_texture, "sigma_px": round(sigma, 2)}
        if morph_roi is not None:
            roi = (
                min(roi[0], morph_roi[0]),
                min(roi[1], morph_roi[1]),
                max(roi[2], morph_roi[2]),
                max(roi[3], morph_roi[3]),
            )
            mask_info["face_shape"] = shape_info
        keep_alpha = hand_alpha
        if mouth_keep is not None:
            h, w = target_rgb.shape[:2]
            mouth_img = cv2.warpAffine(mouth_keep, aligned.inverse, (w, h), flags=cv2.INTER_LINEAR)
            keep_alpha = mouth_img if keep_alpha is None else np.maximum(keep_alpha, mouth_img)
        if mouth_info:
            mask_info["mouth_content"] = mouth_info
        if keep_alpha is not None:
            with timer.stage("hand_protection"):
                # hands skip the morph, so target_rgb is the original frame there
                result = _keep_target(result, target_rgb, keep_alpha)
        if hand_info:
            mask_info["hands"] = hand_info
        if hints.strength < 1.0:
            result = _mix(original_target, result, hints.strength, roi)
            mask_info["strength"] = round(hints.strength, 3)
        with timer.stage("output_validation"):
            checks = validate_output(result, original_target, roi)
        if cfg.debug_dir:
            self._save_debug(aligned.crop, swapped, mask)
        metadata: dict[str, Any] = {
            "face_roi": list(roi),
            "checks": checks,
            "color_params": color_params,
            "mask": mask_info,
            "warnings": quality_flags(face, "target", backend.crop_size)
            + self._confidence_flags(face, "target"),
        }
        return TargetSwap(image=result, metadata=metadata)

    def _morph_3d(
        self,
        target_rgb: np.ndarray,
        face: DetectedFace,
        points: np.ndarray,
        source_mesh: np.ndarray,
        timer: StageTimer,
    ) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict[str, Any], np.ndarray]:
        """3D face-shape transfer (source mesh shape in the target pose) before the swap."""
        assert self.mesh is not None
        cfg = self.config
        target_mesh, presence = self.mesh.estimate(target_rgb, face.landmarks, _box4(face.bbox))
        yaw = abs(yaw_proxy(points))
        fade = float(np.clip((MESH_YAW_END - yaw) / (MESH_YAW_END - MESH_YAW_START), 0.0, 1.0))
        strength = cfg.face_shape_morph * fade
        info: dict[str, Any] = {"mode": "3d", "presence": round(presence, 3), "strength": 0.0}
        if presence < MESH_PRESENCE or strength <= 0:
            return target_rgb, None, info, points
        current, desired, fixed, info3d = shape_transfer(
            source_mesh, target_mesh, strength, cfg.face_shape_max_shift
        )
        gate = self._morph_gate(target_rgb, face, points, timer)
        if gate is not None and len(current):  # never push skin over hair/background
            desired = current + (desired - current) * gate(current, desired)[:, None]
        info.update(info3d, strength=round(strength, 3))
        shift = np.linalg.norm(desired - current, axis=1).max(initial=0.0)
        if shift < 0.5:
            return target_rgb, None, info, points
        warped, roi = warp_points(target_rgb, current, desired, fixed, target_mesh[:, :2])
        assert self.landmarker is not None
        return warped, roi, info, self.landmarker.estimate(warped, face)

    def _hands(
        self, target_rgb: np.ndarray, face: DetectedFace, timer: StageTimer
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Soft mask (image size) of hands overlapping the face, or None."""
        if self.hands is None:
            return None, {}
        with timer.stage("hand_detection"):
            x0f, y0f, x1f, y1f = (float(v) for v in face.bbox)
            hands = self.hands.detect(target_rgb, (x0f, y0f, x1f, y1f))
            silhouette = hand_mask(hands, target_rgb.shape[:2]) if hands else None
        if silhouette is None:
            return None, {"count": 0}
        x0, y0, x1, y1 = (int(v) for v in face.bbox)
        size = max(x1 - x0, y1 - y0, 1)
        pad = int(HAND_FACE_MARGIN * size)
        h, w = silhouette.shape
        near = silhouette[max(y0 - pad, 0) : min(y1 + pad, h), max(x0 - pad, 0) : min(x1 + pad, w)]
        info: dict[str, Any] = {"count": len(hands), "presence": [h_.presence for h_ in hands]}
        if not near.any():
            info["overlap"] = False
            return None, info
        info["overlap"] = True
        sigma = max(1.0, HAND_FEATHER * size)
        alpha = cv2.GaussianBlur(silhouette.astype(np.float32), (0, 0), sigma)
        return np.clip(alpha, 0.0, 1.0), info

    def _lip_color(
        self,
        swapped: np.ndarray,
        target_crop: np.ndarray,
        valid: np.ndarray,
        target_labels: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Lip colour matching on the swapped crop (lips parsed on both crops)."""
        assert self.parser is not None
        size = swapped.shape[:2][::-1]
        if target_labels is None:
            target_labels = self.parser.labels(target_crop)
        lips_s = class_map(self.parser.labels(swapped), LIP_CLASSES, size, sigma=0) * valid > 0.5
        lips_t = class_map(target_labels, LIP_CLASSES, size, sigma=0) * valid > 0.5
        return match_lip_color(swapped, target_crop, lips_s, lips_t, self.config.lip_color_match)

    def _save_debug(self, aligned: np.ndarray, swapped: np.ndarray, mask: np.ndarray) -> None:
        """Opt-in debug artifacts (contain face crops; delete the folder after use)."""
        assert self.config.debug_dir is not None
        self._debug_counter += 1
        folder = Path(self.config.debug_dir) / f"{int(time.time())}-{self._debug_counter:04d}"
        mask_rgb = np.repeat((mask * 255.0 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
        for name, image in (
            ("aligned_target.png", aligned),
            ("swapped_crop.png", swapped),
            ("mask.png", mask_rgb),
        ):
            write_image_atomic(image, folder / name, overwrite=True, provenance=True)
        logger.debug("debug artifacts written (opt-in)")
