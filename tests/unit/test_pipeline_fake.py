"""Pipeline orchestration with fake components (no model weights needed)."""

import numpy as np
import pytest

from localfaceswap.analysis.alignment import arcface_template
from localfaceswap.config import SwapConfig
from localfaceswap.core.pipeline import StageTimer, SwapPipeline
from localfaceswap.exceptions import (
    ConfigError,
    FaceNotFoundError,
    InvalidFaceSelectionError,
)
from tests.conftest import face_at, synthetic_image


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces

    def detect(self, image):
        return list(self.faces)


class FakeEncoder:
    def encode(self, image, face):
        v = np.ones(512, np.float32)
        return v / np.linalg.norm(v)


class FakeBackend:
    name = "fake"
    model_id = "fake"
    crop_size = 128
    required_identity_encoder = "fake"
    providers = ["CPUExecutionProvider"]

    def alignment_template(self):
        return arcface_template(128)

    def prepare_identity(self, embedding):
        return embedding.reshape(1, -1)

    def swap(self, source_identity, target_face):
        return (255 - target_face).astype(np.uint8)


def make_pipeline(faces, landmarker=None, parser=None, restorer=None, **cfg):
    """Static masks by default; landmark/mouth/occlusion tests pass fakes explicitly."""
    if landmarker is None:
        cfg.setdefault("mask_mode", "soft")
        cfg.setdefault("mouth_mask", False)
    if parser is None:
        cfg.setdefault("occlusion_mask", False)
    return SwapPipeline(
        SwapConfig(**cfg),
        FakeDetector(faces),
        FakeEncoder(),
        FakeBackend(),
        landmarker,
        parser,
        restorer,
    )


def test_swap_preserves_size_and_background_and_inputs():
    target = synthetic_image(400, 600, seed=1)
    source = synthetic_image(300, 300, seed=2)
    target_before, source_before = target.copy(), source.copy()
    pipe = make_pipeline([face_at(300, 200, 0.9)])
    timer = StageTimer()
    identity = pipe.extract_identity(source, timer)
    swapped = pipe.swap_target(identity, target, timer)
    out = swapped.image
    assert out.shape == target.shape and out.dtype == np.uint8
    assert np.array_equal(target, target_before) and np.array_equal(source, source_before)
    x0, y0, x1, y1 = swapped.metadata["face_roi"]
    outside = np.ones(target.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(out[outside], target[outside])
    assert swapped.metadata["checks"]["outside_changed_pixels"] == 0
    for stage in (
        "source_detection",
        "identity_extraction",
        "target_detection",
        "alignment",
        "swap_inference",
        "mask_generation",
        "color_matching",
        "blending",
        "output_validation",
    ):
        assert stage in timer.timings


def test_color_matching_disabled_skips_stage():
    pipe = make_pipeline([face_at(300, 200, 0.9)], color_matching=False)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=3), timer)
    pipe.swap_target(identity, synthetic_image(400, 600), timer)
    assert "color_matching" not in timer.timings


def test_face_not_found_and_invalid_index():
    timer = StageTimer()
    with pytest.raises(FaceNotFoundError):
        make_pipeline([]).extract_identity(synthetic_image(), timer)
    pipe = make_pipeline([face_at(300, 200, 0.9)], target_face_index=3)
    identity = pipe.extract_identity(synthetic_image(), timer)
    with pytest.raises(InvalidFaceSelectionError):
        pipe.swap_target(identity, synthetic_image(400, 600), timer)


def test_face_near_border_has_no_black_seam():
    target = np.full((300, 300, 3), 200, np.uint8)
    pipe = make_pipeline([face_at(20, 20, 0.8)], color_matching=False)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(), timer)
    out = pipe.swap_target(identity, target, timer).image
    # Fake swap inverts the crop; the out-of-image (black) crop area maps outside the
    # image, so no pixel may become darker than the inverted value 55.
    assert out.min() >= 54


def test_timer_records_on_exception():
    timer = StageTimer()
    with pytest.raises(RuntimeError), timer.stage("boom"):
        raise RuntimeError("x")
    assert "boom" in timer.timings


def fake_106(cx, cy, r, mouth_gap):
    """106 points: elliptical jaw contour, brows and an open/closed inner mouth."""
    from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106

    pts = np.tile(np.array([cx, cy], np.float32), (106, 1))
    for i, idx in enumerate(JAW_CONTOUR_106):  # from left temple, under the chin, to right
        a = np.pi * (1.0 - i / (len(JAW_CONTOUR_106) - 1))
        pts[idx] = [cx + r * np.cos(a), cy + 0.2 * r + r * np.sin(a)]
    for i, idx in enumerate(EYEBROWS_106):
        pts[idx] = [cx - 0.6 * r + 1.2 * r * i / (len(EYEBROWS_106) - 1), cy - 0.45 * r]
    my = cy + 0.5 * r
    pts[52], pts[61] = [cx - 0.35 * r, my], [cx + 0.35 * r, my]
    for (up, low), dx in zip(((66, 54), (62, 60), (70, 57)), (-0.15, 0.0, 0.15), strict=True):
        pts[up] = [cx + dx * r, my - mouth_gap / 2]
        pts[low] = [cx + dx * r, my + mouth_gap / 2]
    pts[65], pts[69] = [cx - 0.3 * r, my], [cx + 0.3 * r, my]
    return pts


class FakeLandmarker:
    def __init__(self, points):
        self.points = points

    def estimate(self, image, face):
        return self.points.copy()


class FakeParser:
    """Marks a square in the crop as an occluder (not replaceable)."""

    def labels(self, crop):
        return None  # labels are only consumed by the real parser helpers

    def replaceable_mask(self, crop, labels=None):
        m = np.ones(crop.shape[:2], np.float32)
        m[20:50, 20:50] = 0.0
        return m


def test_missing_optional_models_is_config_error():
    with pytest.raises(ConfigError):
        SwapPipeline(SwapConfig(), FakeDetector([]), FakeEncoder(), FakeBackend())


def test_landmark_mouth_and_occlusion_masks_keep_target_pixels():
    from localfaceswap.analysis.alignment import align_face, apply_affine

    target = synthetic_image(400, 600, seed=5)
    face = face_at(300, 200, 1.2)
    pts = fake_106(300, 205, 70, mouth_gap=24)
    pipe = make_pipeline(
        [face], FakeLandmarker(pts), FakeParser(), color_matching=False, occlusion_mask=True
    )
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=6), timer)
    res = pipe.swap_target(identity, target, timer)
    out = res.image
    assert res.metadata["mask"]["mouth_protected"] is True
    assert {"landmarks", "occlusion_mask"} <= set(timer.timings)
    # inner-mouth center keeps the target exactly (away from the feathered edge)
    mx, my = 300, int(205 + 0.5 * 70)
    assert np.array_equal(
        out[my - 2 : my + 3, mx - 5 : mx + 6], target[my - 2 : my + 3, mx - 5 : mx + 6]
    )
    # occluder square (crop 20..50) keeps the target at its center
    aligned = align_face(target, face.landmarks, arcface_template(128), 128)
    ox, oy = apply_affine(aligned.inverse, np.array([[35.0, 35.0]]))[0].round().astype(int)
    assert np.array_equal(out[oy, ox], target[oy, ox])
    # and the face itself was swapped (fake swap inverts colors)
    cx, cy = apply_affine(aligned.inverse, np.array([[64.0, 70.0]]))[0].round().astype(int)
    assert np.abs(out[cy, cx].astype(int) - (255 - target[cy, cx].astype(int))).max() <= 3


def test_closed_mouth_is_not_protected():
    pts = fake_106(300, 205, 70, mouth_gap=1)
    pipe = make_pipeline([face_at(300, 200, 1.2)], FakeLandmarker(pts), occlusion_mask=False)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=7), timer)
    res = pipe.swap_target(identity, synthetic_image(400, 600, seed=8), timer)
    assert res.metadata["mask"]["mouth_protected"] is False


def test_pixel_boost_reassembles_sub_crops():
    pipe = make_pipeline([face_at(300, 200, 0.9)], swap_resolution=256)
    crop = synthetic_image(256, 256, seed=9)
    boosted = pipe.run_swap(np.ones((1, 512), np.float32), crop, 2)
    assert boosted.shape == crop.shape and np.array_equal(boosted, 255 - crop)
    assert pipe.boost_factor(face_at(300, 200, 0.9)) == 2


def test_auto_boost_rule_and_swap_resolution_metadata():
    pipe = make_pipeline([face_at(300, 200, 3.0)], swap_resolution="auto", color_matching=False)
    assert pipe.boost_factor(face_at(300, 200, 3.0)) == 2  # ~336 px face > 256
    assert pipe.boost_factor(face_at(300, 200, 1.0)) == 1
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=10), timer)
    res = pipe.swap_target(identity, synthetic_image(600, 800, seed=11), timer)
    assert res.metadata["mask"]["swap_resolution"] == 256


class IdentityRestorer:
    """Fake ONNX session for FaceRestorer: brightens the crop by a constant."""

    def __init__(self, size):
        from localfaceswap.runtime.onnx import TensorSpec

        self.inputs = [TensorSpec("input", (1, 3, size, size), "tensor(float)")]
        self.outputs = [TensorSpec("output", (1, 3, size, size), "tensor(float)")]
        self.model_id = "fake_restorer"

    @property
    def input_names(self):
        return ["input"]

    def run(self, feeds, names=None):
        return [np.clip(feeds["input"] + 0.2, -1, 1)]


def test_restoration_stage_respects_mask_and_mouth_protection():
    from localfaceswap.processing.restoration import FaceRestorer

    restorer = FaceRestorer(IdentityRestorer(256), size=256, template="arcface_128_x2", blend=1.0)
    target = synthetic_image(400, 600, seed=12)
    face = face_at(300, 200, 1.2)
    pts = fake_106(300, 205, 70, mouth_gap=24)
    options = dict(color_matching=False, enhancement=True, enhancement_min_upscale=1.0)
    pipe = make_pipeline([face], FakeLandmarker(pts), None, restorer=restorer, **options)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=13), timer)
    res = pipe.swap_target(identity, target, timer)
    assert "enhancement" in timer.timings and res.metadata["mask"]["enhancement"]
    x0, y0, x1, y1 = res.metadata["face_roi"]
    outside = np.ones(target.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(res.image[outside], target[outside])
    mx, my = 300, int(205 + 0.5 * 70)  # protected inner mouth keeps the target pixels
    assert np.array_equal(
        res.image[my - 2 : my + 3, mx - 4 : mx + 5], target[my - 2 : my + 3, mx - 4 : mx + 5]
    )


def test_restorer_contract_check():
    from localfaceswap.exceptions import ModelLoadError
    from localfaceswap.processing.restoration import FaceRestorer

    with pytest.raises(ModelLoadError):
        FaceRestorer(IdentityRestorer(256), size=512, template="ffhq_512", blend=0.8)


def test_low_confidence_faces_are_reported():
    """Faces found only through the detection fallback threshold carry a warning."""
    pipe = make_pipeline([face_at(300, 200, 1.2, conf=0.4)], color_matching=False)
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=6), timer)
    assert "source_face_low_confidence" in identity.warnings
    res = pipe.swap_target(identity, synthetic_image(400, 600, seed=5), timer)
    assert "target_face_low_confidence" in res.metadata["warnings"]
    confident = make_pipeline([face_at(300, 200, 1.2)], color_matching=False)
    assert (
        "source_face_low_confidence"
        not in confident.extract_identity(synthetic_image(seed=6), timer).warnings
    )


class CountingBackend(FakeBackend):
    def __init__(self, providers):
        self.providers = providers
        self.calls = 0

    def swap(self, source_identity, target_face):
        self.calls += 1
        return super().swap(source_identity, target_face)


@pytest.mark.parametrize(
    ("providers", "setting", "resolution", "expected_calls"),
    [
        (["CPUExecutionProvider"], None, 128, 1),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], None, 128, 1),  # default: 1 on GPU too
        (["CPUExecutionProvider"], 2, 128, 2),
        (["CUDAExecutionProvider"], 2, 128, 2),
        (["CUDAExecutionProvider"], 2, 256, 8),  # 2 passes x 4 pixel-boost sub-crops
    ],
)
def test_swap_passes(providers, setting, resolution, expected_calls):
    backend = CountingBackend(providers)
    passes = {} if setting is None else {"swap_passes": setting}
    pipe = SwapPipeline(
        SwapConfig(mask_mode="soft", mouth_mask=False, color_matching=False,
                   swap_resolution=resolution, **passes),
        FakeDetector([face_at(300, 200, 0.9)]),
        FakeEncoder(),
        backend,
    )  # fmt: skip
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=3), timer)
    target = synthetic_image(400, 600, seed=4)
    res = pipe.swap_target(identity, target, timer)
    assert backend.calls == expected_calls
    assert res.metadata["mask"]["swap_passes"] == expected_calls // (4 if resolution == 256 else 1)
    if expected_calls % 2 == 0 and resolution == 128:
        # the fake swap inverts colours: two passes give the crop back -> face unchanged
        cx, cy = 300, 200
        assert np.abs(res.image[cy, cx].astype(int) - target[cy, cx].astype(int)).max() <= 3


def test_lip_color_match_profiles():
    from localfaceswap.config import load_config

    assert load_config(env={}, profile="fast").lip_color_match == 0.0
    for profile in ("balanced", "high"):
        cfg = load_config(env={}, profile=profile)
        assert cfg.lip_color_match == 1.0
    assert load_config(env={}, profile="balanced", lip_color_match=0.0).lip_color_match == 0.0


def test_every_profile_defaults_to_one_pass():
    from localfaceswap.config import load_config

    for profile in ("fast", "balanced", "high"):
        assert load_config(env={}, profile=profile).swap_passes == 1


class SkinLipParser:
    """Skin over the whole crop with a lip block (labels at parser resolution 256)."""

    def labels(self, crop):
        labels = np.ones((256, 256), np.int64)
        labels[170:190, 100:156] = 12
        return labels

    def replaceable_mask(self, crop, labels=None):
        return np.ones(crop.shape[:2], np.float32)


def test_lip_match_runs_on_the_swapped_crop():
    target = synthetic_image(400, 600, seed=7)
    pipe = make_pipeline(
        [face_at(300, 200, 0.9)],
        parser=SkinLipParser(),
        color_matching=False,
        lip_color_match=1.0,
    )
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=8), timer)
    res = pipe.swap_target(identity, target, timer)
    info = res.metadata["mask"]["lip_color"]
    assert info["applied"] is True and len(info["shift"]) == 3
    assert "lip_color" in timer.timings
    assert res.image.shape == target.shape


def test_lip_match_requires_the_parser():
    with pytest.raises(ConfigError):
        make_pipeline([face_at(300, 200, 0.9)], lip_color_match=0.5)


class FakeHands:
    """One upright hand whose index finger lies across the face (cx=300, cy=200)."""

    def __init__(self, found=True):
        self.found = found

    def detect(self, image, face_box):
        from localfaceswap.analysis.hands import Hand
        from tests.unit.test_hands import _hand_points

        return (
            [Hand(points=_hand_points((270.0, 330.0), 30.0), presence=0.97)] if self.found else []
        )


def _pipe_with_hands(hands, **cfg):
    cfg.setdefault("mask_mode", "soft")
    cfg.setdefault("mouth_mask", False)
    cfg.setdefault("occlusion_mask", False)
    return SwapPipeline(
        SwapConfig(color_matching=False, hand_protection=True, **cfg),
        FakeDetector([face_at(300, 200, 0.9)]),
        FakeEncoder(),
        FakeBackend(),
        hands=hands,
    )


def test_hand_protection_keeps_the_target_hand():
    target = synthetic_image(400, 600, seed=9)
    timer = StageTimer()
    pipe = _pipe_with_hands(FakeHands())
    identity = pipe.extract_identity(synthetic_image(seed=10), timer)
    res = pipe.swap_target(identity, target, timer)
    info = res.metadata["mask"]["hands"]
    assert info["count"] == 1 and info["overlap"] is True
    from tests.unit.test_hands import _hand_points

    pts = _hand_points((270.0, 330.0), 30.0)
    for i in (7, 11, 15):  # finger joints inside the swapped face area
        x, y = np.round(pts[i]).astype(int)
        assert np.abs(res.image[y, x].astype(int) - target[y, x].astype(int)).max() <= 1
    # the face away from the hand is still swapped (fake swap inverts colours)
    assert np.abs(res.image[170, 330].astype(int) - target[170, 330].astype(int)).max() > 30
    assert {"hand_detection", "hand_protection"} <= set(timer.timings)


def test_hand_protection_without_hands_changes_nothing():
    target = synthetic_image(400, 600, seed=9)
    timer = StageTimer()
    plain = make_pipeline([face_at(300, 200, 0.9)], color_matching=False)
    pipe = _pipe_with_hands(FakeHands(found=False))
    identity = pipe.extract_identity(synthetic_image(seed=10), timer)
    a = plain.swap_target(identity, target, timer).image
    res = pipe.swap_target(identity, target, timer)
    assert res.metadata["mask"]["hands"] == {"count": 0} and np.array_equal(res.image, a)


def test_hand_protection_requires_the_model():
    with pytest.raises(ConfigError):
        _pipe_with_hands(None)


def test_remove_hands_fills_only_the_hand_region():
    from localfaceswap.analysis.alignment import align_face
    from localfaceswap.core.pipeline import _remove_hands

    target = np.full((400, 600, 3), (200, 150, 120), np.uint8)
    target[150:260, 260:300] = (60, 200, 60)  # a "finger" of another colour on the face
    alpha = np.zeros(target.shape[:2], np.float32)
    alpha[146:264, 256:304] = 1.0
    aligned = align_face(target, face_at(300, 200, 0.9).landmarks, arcface_template(128), 128)
    filled = _remove_hands(aligned.crop, alpha, aligned.forward)
    assert filled.shape == aligned.crop.shape and filled.dtype == np.uint8
    green = (filled[..., 1].astype(int) - filled[..., 0].astype(int)) > 60
    assert not green.any()  # the hand is gone from the swap input
    import cv2

    hole = cv2.warpAffine(alpha, aligned.forward, (128, 128)) > 0
    outside = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0
    assert outside.any() and np.array_equal(filled[outside], aligned.crop[outside])
    no_hand = _remove_hands(aligned.crop, np.zeros_like(alpha), aligned.forward)
    assert no_hand is aligned.crop


def test_3d_face_shape_needs_the_face_mesh_and_high_uses_it():
    from localfaceswap.config import load_config

    with pytest.raises(ConfigError):
        make_pipeline(
            [face_at(300, 200, 0.9)],
            FakeLandmarker(fake_106(300, 205, 70, 0)),
            face_shape_mode="3d",
            face_shape_morph=0.75,
        )
    assert load_config(env={}, profile="high").face_shape_mode == "3d"
    assert load_config(env={}, profile="balanced").face_shape_mode == "2d"


class _ResultLandmarker:
    """Target points on the first call (target), ``result`` points afterwards (the swap)."""

    def __init__(self, target, result):
        self.calls = [target, result]

    def estimate(self, image, face):
        return (self.calls.pop(0) if len(self.calls) > 1 else self.calls[0]).copy()


def test_mouth_refine_moves_the_swapped_opening_to_the_target():
    target_pts = fake_106(300, 205, 70, mouth_gap=24)
    narrow = fake_106(300, 205, 70, mouth_gap=10)  # the swap narrowed the opening
    pipe = make_pipeline([face_at(300, 200, 1.2)], _ResultLandmarker(target_pts, narrow),
                         color_matching=False, occlusion_mask=False, mouth_refine=0.5)  # fmt: skip
    timer = StageTimer()
    identity = pipe.extract_identity(synthetic_image(seed=6), timer)
    res = pipe.swap_target(identity, synthetic_image(400, 600, seed=5), timer)
    info = res.metadata["mask"]["mouth_refine"]
    assert info["max_move_px"] > 3 and {"landmark_refine", "mouth_refine"} <= set(timer.timings)


def test_refine_stages_require_the_landmark_model():
    from localfaceswap.core.pipeline import needs_landmarks

    base = {"mask_mode": "soft", "mouth_mask": False, "source_cleanup": "off",
            "face_shape_morph": 0.0, "enhancement": False}  # fmt: skip
    assert not needs_landmarks(SwapConfig(**base))
    assert needs_landmarks(SwapConfig(**base, mouth_refine=0.5))
    assert needs_landmarks(SwapConfig(**base, eye_refine=0.5))
