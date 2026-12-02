"""Configuration schema and loading.

Precedence (highest first): explicit overrides (CLI args / API kwargs) > environment
variables > YAML config file > quality-profile preset > defaults.

All thresholds below are *initial* values that still need calibration on a validation
set; they are not benchmarked guarantees.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from localfaceswap.exceptions import ConfigError

Device = Literal["cpu", "cuda"]
FaceSelection = Literal["index", "largest", "center"]
QualityProfile = Literal["fast", "balanced", "high"]
MaskMode = Literal["landmark", "soft", "ellipse"]

GLASSES_CORRECTION_DEFAULT = 1.5  # balanced/high (chosen on smoke+development, see README)
LIP_COLOR_MATCH_DEFAULT = 1.0  # balanced/high (development A/B: lip dE 8.3 -> 4.1, see README)

# Quality profile presets (docs/foundation_plan/04 section 3). Explicit settings win.
PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "mask_mode": "ellipse",
        "color_matching": False,
        "mouth_mask": False,
        "occlusion_mask": False,
        "enhancement": False,
        "face_shape_morph": 0.0,
        "edge_guard": "off",
        "source_cleanup": "off",
        "glasses_correction": 0.0,
    },
    "balanced": {
        "mask_mode": "landmark",
        "color_matching": True,
        "mouth_mask": True,
        "occlusion_mask": False,
        "enhancement": True,
        "enhancement_model": "gpen_bfr_256",
        "face_shape_morph": 0.75,
        "edge_guard": "parsing",
        "source_cleanup": "analyze",
        "glasses_correction": GLASSES_CORRECTION_DEFAULT,
        "lip_color_match": LIP_COLOR_MATCH_DEFAULT,
        "mouth_content": True,
    },
    "high": {
        "mask_mode": "landmark",
        "color_matching": True,
        "mouth_mask": True,
        "occlusion_mask": True,
        "enhancement": True,
        "enhancement_model": "gpen_bfr_512",
        "edge_guard": "parsing",
        "source_cleanup": "analyze",
        "glasses_correction": GLASSES_CORRECTION_DEFAULT,
        "lip_color_match": LIP_COLOR_MATCH_DEFAULT,
        "face_shape_morph": 0.75,
        "hand_protection": True,
        "mouth_content": True,
        "face_shape_mode": "3d",
        "skin_texture": 0.7,
    },
}

ENV_PREFIX = "LOCALFACESWAP_"
ENV_CONFIG_PATH = ENV_PREFIX + "CONFIG"
ENV_MAPPING: dict[str, str] = {
    ENV_PREFIX + "DEVICE": "device",
    ENV_PREFIX + "BACKEND": "backend",
    ENV_PREFIX + "THREADS": "threads",
    ENV_PREFIX + "STRICT_PROVIDER": "strict_provider",
    ENV_PREFIX + "MODEL_MANIFEST": "manifest_path",
    ENV_PREFIX + "CACHE_DIR": "cache_dir",
    ENV_PREFIX + "LICENSE_USAGE": "license_usage",
    ENV_PREFIX + "LOG_LEVEL": "log_level",
}

# Nested YAML key -> flat SwapConfig field.
YAML_MAPPING: dict[tuple[str, str], str] = {
    ("application", "mode"): "_mode",
    ("application", "output_format"): "output_format",
    ("application", "max_image_pixels"): "max_image_pixels",
    ("application", "max_file_bytes"): "max_file_bytes",
    ("application", "provenance_metadata"): "provenance_metadata",
    ("application", "debug_dir"): "debug_dir",
    ("runtime", "provider"): "device",
    ("runtime", "threads"): "threads",
    ("runtime", "strict_provider"): "strict_provider",
    ("detection", "input_size"): "_input_size",  # single size (alias)
    ("detection", "input_sizes"): "detection_sizes",
    ("detection", "confidence_threshold"): "detection_threshold",
    ("detection", "fallback_threshold"): "detection_fallback_threshold",
    ("detection", "nms_threshold"): "nms_threshold",
    ("detection", "selection"): "face_selection",
    ("swap", "backend"): "backend",
    ("swap", "preserve_target_resolution"): "_preserve_target_resolution",
    ("swap", "source_face_index"): "source_face_index",
    ("swap", "target_face_index"): "target_face_index",
    ("quality", "profile"): "profile",
    ("quality", "mask_mode"): "mask_mode",
    ("quality", "feather_strength"): "feather_strength",
    ("quality", "color_matching"): "color_matching",
    ("quality", "color_mode"): "color_mode",
    ("quality", "swap_resolution"): "swap_resolution",
    ("quality", "swap_passes"): "swap_passes",
    ("quality", "blend_mode"): "blend_mode",
    ("quality", "detail_transfer"): "detail_transfer",
    ("quality", "mouth_mask"): "mouth_mask",
    ("quality", "face_shape_morph"): "face_shape_morph",
    ("quality", "face_shape_max_shift"): "face_shape_max_shift",
    ("quality", "edge_guard"): "edge_guard",
    ("quality", "source_cleanup"): "source_cleanup",
    ("quality", "glasses_correction"): "glasses_correction",
    ("quality", "mouth_open_threshold"): "mouth_open_threshold",
    ("quality", "occlusion_mask"): "occlusion_mask",
    ("quality", "lip_color_match"): "lip_color_match",
    ("quality", "hand_protection"): "hand_protection",
    ("quality", "mouth_content"): "mouth_content",
    ("quality", "face_shape_mode"): "face_shape_mode",
    ("quality", "skin_texture"): "skin_texture",
    ("quality", "eye_refine"): "eye_refine",
    ("quality", "mouth_refine"): "mouth_refine",
    ("quality", "enhancement"): "enhancement",
    ("quality", "enhancement_model"): "enhancement_model",
    ("quality", "enhancement_blend"): "enhancement_blend",
    ("quality", "enhancement_min_upscale"): "enhancement_min_upscale",
    ("models", "manifest"): "manifest_path",
    ("models", "cache_dir"): "cache_dir",
    ("models", "license_usage"): "license_usage",
    ("models", "license_check"): "license_check",
    ("logging", "level"): "log_level",
    ("logging", "log_personal_data"): "log_personal_data",
}


class SwapConfig(BaseModel):
    """Validated, immutable engine configuration (public API)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: str = "inswapper"
    device: Device = "cpu"
    source_face_index: int = 0
    target_face_index: int = 0
    face_selection: FaceSelection = "index"
    enhancement: bool = False
    strict_provider: bool = True

    threads: int = Field(default=0, ge=0, le=256)  # 0 = ONNX Runtime default
    # Multi-scale detection: SCRFD misses very large (close-up) faces at 640 and small
    # faces in large images at 320, so both scales are run and merged with NMS.
    detection_sizes: tuple[int, ...] = (320, 640)
    detection_threshold: float = Field(default=0.6, gt=0.0, lt=1.0)
    # Used only when no face reaches ``detection_threshold`` (heavily occluded faces score
    # low); such faces are reported with a ``*_face_low_confidence`` warning. None = off.
    detection_fallback_threshold: float | None = Field(default=0.3, gt=0.0, lt=1.0)
    nms_threshold: float = Field(default=0.4, gt=0.0, lt=1.0)

    profile: QualityProfile = "balanced"
    # Defaults equal the "balanced" profile preset.
    mask_mode: MaskMode = "landmark"  # 106-point jaw contour (soft/ellipse: static masks)
    feather_strength: float = Field(default=0.12, gt=0.0, le=0.5)
    color_matching: bool = True
    # "local": low-frequency lighting/skin-tone transfer from the target's skin (seamless
    # edges, follows one-sided light); "global": bounded mean/std transfer (video default).
    color_mode: Literal["local", "global"] = "local"
    # Swap resolution: 128 = native InSwapper crop; 256/512 = "pixel boost" (the aligned
    # crop is split into 4/16 interleaved 128 px sub-crops, each swapped, then re-interleaved;
    # ~4x/16x inference cost). "auto": 256 when the target face is larger than 256 px.
    swap_resolution: Literal["auto", 128, 256, 512] = 128
    # InSwapper passes: 2 swaps the already swapped crop once more with the same identity
    # (stronger source identity; development A/B: identity proxy 0.784 -> 0.793, CPU time
    # 4.1 -> 5.8 s). Default 1 on every provider; 2 is opt-in.
    swap_passes: Literal[1, 2] = 1
    blend_mode: Literal["alpha", "two_band"] = "two_band"
    # Adds the target's fine texture where the swap was upscaled (off: restoration does
    # this better; useful with enhancement disabled).
    detail_transfer: float = Field(default=0.0, ge=0.0, le=1.0)
    # Face restoration after composition (only when the face is upscaled more than
    # ``enhancement_min_upscale`` x from the swap crop). Field default False = plan
    # contract; the "balanced"/"high" profiles enable it.
    enhancement_model: Literal["gpen_bfr_256", "gpen_bfr_512", "gfpgan_1.4"] = "gpen_bfr_256"
    enhancement_blend: float = Field(default=0.8, ge=0.0, le=1.0)
    enhancement_min_upscale: float = Field(default=1.5, ge=1.0)
    mouth_mask: bool = True  # keep the target's inner mouth when it is open
    # Move the target's jaw/cheek contour toward the source face shape before swapping
    # (0 = off, 1 = full source shape). ``face_shape_max_shift``: per-point limit as a
    # fraction of the canonical crop.
    face_shape_morph: float = Field(default=0.0, ge=0.0, le=1.0)
    face_shape_max_shift: float = Field(default=0.12, gt=0.0, le=0.3)
    # Skin edge guard: outside the face core the swap/restoration mask is scaled by the
    # target's skin likelihood, and the morph may only push the outline over skin.
    # "color": per-face skin colour model (free); "parsing": also BiSeNet skin/neck classes
    # (catches blond/skin-coloured hair, ~+0.25 s unless the parser is already loaded);
    # "off": disabled. true/false are accepted as "color"/"off".
    edge_guard: Literal["off", "color", "parsing"] = "color"
    # Source occluders (glasses, hair/hat/hand/object over the face); needs the face parser.
    # "analyze": find them, warn (sunglasses, hair over eyes/face) and stop the face-shape
    #   morph from trusting a covered source outline; the source pixels are not changed.
    # "fill": also fill glasses frames / hair / objects before identity encoding. Removes
    #   ghost glasses frames but lowers identity similarity (even a perfect fill moves the
    #   ArcFace embedding further than the occluder itself), so it is opt-in.
    # "off": disabled. true/false are accepted as "fill"/"off".
    source_cleanup: Literal["off", "analyze", "fill"] = "off"
    # Ghost glasses: when the source analysis finds glasses, remove the excess of the source
    # embedding along learned "wearing glasses" directions (models: glasses_basis_w600k_r50)
    # with this strength; 0 disables. Needs source_cleanup analyze/fill. No extra inference.
    glasses_correction: float = Field(default=0.0, ge=0.0, le=3.0)
    mouth_open_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    # Opt-in BiSeNet parsing (keep hair/hands/objects). Development A/B: +~9% time and
    # -0.05 identity proxy vs the landmark mask for little visible gain, so off by default.
    occlusion_mask: bool = False
    # Moves the swapped lips' colour this fraction towards the target's lips (face parser,
    # the swapped crop is parsed once more; balanced/high: 1.0). 0 = off.
    lip_color_match: float = Field(default=0.0, ge=0.0, le=1.0)
    # Keep the target's hands over the face (MediaPipe hand landmarks; skin-coloured fingers
    # pass every colour/parsing cue). Needs the "hands" extra and mediapipe_hand_landmarker.
    # high: on (development: 1/50 pairs had a hand on the face, the other 49 were unchanged).
    hand_protection: bool = False
    # Keep mouth content the landmarks miss (face parser): a tongue sticking out, food or a
    # straw, and the inner mouth (teeth/tongue) of a slightly open mouth. balanced/high: on.
    mouth_content: bool = False
    # Face-shape morph geometry: "2d" moves the jaw contour in a canonical 2D frame (fades
    # out with yaw); "3d" transfers the source shape with MediaPipe 478-point meshes in the
    # target's head pose (jaw, cheeks, nose, forehead; expression regions fixed). Needs the
    # "hands" extra (LiteRT) and mediapipe_face_landmarker.
    face_shape_mode: Literal["2d", "3d"] = "2d"
    # Large upscaled faces: replace the finest band of the swapped skin with the target's
    # (pores/grain) on the target's skin only (face parser; eyes, brows, lips excluded).
    skin_texture: float = Field(default=0.0, ge=0.0, le=1.0)
    # After the swap: move the result's 106-point eye contours this fraction towards the
    # target's (a squinting/smiling source leaks into the eye opening and position).
    eye_refine: float = Field(default=0.0, ge=0.0, le=1.0)
    # After the swap: move the result's mouth opening (inner lips + corners) this fraction
    # towards the target's, then keep the target's teeth even in a thin gap (needs
    # mouth_content). InSwapper narrows/shifts the opening, so pasted teeth were cut.
    mouth_refine: float = Field(default=0.0, ge=0.0, le=1.0)

    max_image_pixels: int = Field(default=40_000_000, ge=1)
    max_file_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    output_format: Literal["png", "jpg"] = "png"
    provenance_metadata: bool = True
    debug_dir: str | None = None

    manifest_path: str | None = None
    cache_dir: str = ".cache/models"
    license_usage: Literal["research", "commercial"] = "research"
    # License gate + license warnings + the --accept-license requirement of
    # `models download`. false = personal, non-commercial use on your own machine: models
    # load without the gate and without warnings (checksums are still verified).
    license_check: bool = True

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_personal_data: bool = False

    @field_validator("backend")
    @classmethod
    def _normalize_backend(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @field_validator("edge_guard", mode="before")
    @classmethod
    def _guard_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return "color" if value else "off"
        return value

    @field_validator("source_cleanup", mode="before")
    @classmethod
    def _cleanup_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return "fill" if value else "off"
        return value

    @model_validator(mode="after")
    def _fallback_below_threshold(self) -> SwapConfig:
        fallback = self.detection_fallback_threshold
        if fallback is not None and fallback >= self.detection_threshold:
            raise ValueError("detection_fallback_threshold must be below detection_threshold")
        return self

    @field_validator("detection_sizes", mode="before")
    @classmethod
    def _coerce_sizes(cls, value: Any) -> Any:
        if isinstance(value, int):
            return (value,)
        if isinstance(value, str):
            return tuple(int(v) for v in value.replace(",", " ").split())
        return value

    @field_validator("detection_sizes")
    @classmethod
    def _valid_sizes(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("detection_sizes must not be empty")
        for size in value:
            if size % 32 != 0 or not 64 <= size <= 2048:
                raise ValueError("detection sizes must be multiples of 32 in [64, 2048]")
        return tuple(sorted(set(value)))

    def config_hash(self) -> str:
        """Stable hash of the configuration (for benchmark reproducibility)."""
        payload = self.model_dump_json(exclude={"debug_dir"}).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class VideoConfig(BaseModel):
    """Video-specific settings (YAML section ``video``). Initial values, uncalibrated."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Run the (multi-scale) detector every N frames; 106-point landmarks track in between.
    detection_interval: int = Field(default=5, ge=1, le=300)
    # Cosine similarity needed to re-associate the selected target person (ArcFace).
    identity_threshold: float = Field(default=0.3, ge=-1.0, le=1.0)
    # Landmark jump (in inter-ocular distances) that invalidates the track.
    max_landmark_jump: float = Field(default=0.5, gt=0.0)
    # Occlusion: when the detector misses the tracked face (hand/object over it), keep
    # following its landmarks for up to this many frames (0 = drop the track at once).
    coast_frames: int = Field(default=10, ge=0, le=300)
    # A face lost at most this many frames ago is taken back without an ArcFace check when
    # it is the only face at the same place (never after an identity rejection/scene cut).
    reacquire_frames: int = Field(default=15, ge=0, le=300)
    # HSV histogram correlation below which a scene cut is declared.
    scene_cut_threshold: float = Field(default=0.6, ge=-1.0, le=1.0)
    smoothing: bool = True  # landmark smoothing (centred window, or One Euro with window 0)
    # Centred (zero-lag) smoothing: half-width in seconds of the window around each frame;
    # frames are delayed by this much (at most MAX_LOOKAHEAD_FRAMES). The rigid head motion
    # (position/scale/roll = where the swapped face is placed) gets a per-frame bandwidth
    # (still: wide linear fit, changing motion: quadratic / narrower). Two local test clips
    # (30/60 fps, frontal segments): alignment jitter 0.70/0.97 -> 0.18/0.54 % IOD
    # (One Euro 1.5/50: 0.61/0.74); synthetic 1-3 Hz head motion never worse than raw.
    # 0 = the causal One Euro filter below (lags moving heads, little smoothing at rest).
    smoothing_window: float = Field(default=0.1, ge=0.0, le=0.5)
    # Expression (lips, eyes, jaw in the aligned face frame): light smoothing only, so the
    # mouth keeps up with speech.
    smoothing_shape_window: float = Field(default=0.034, ge=0.0, le=0.5)
    smoothing_min_cutoff: float = Field(default=1.5, gt=0.0)  # Hz (One Euro, window 0)
    # Face-mask temporal consistency: weight of the previous frame's mask (warped into the
    # current crop) where the target crop did not change; 0 = per-frame masks. Opt-in: on a
    # 30 fps test clip (high profile) edge-band flicker 0.857 -> 0.842 (0.6), i.e. noise.
    mask_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    # speed coefficient (IOD/s). 5 made the swapped face lag a moving head by 0.035 IOD on
    # average (synthetic FFHQ clips, 30 fps); 50: 0.010 with still-low jitter at rest.
    smoothing_beta: float = Field(default=50.0, ge=0.0)
    color_smoothing: float = Field(default=0.8, ge=0.0, lt=1.0)  # EMA weight of history
    mouth_close_ratio: float = Field(default=0.75, gt=0.0, le=1.0)  # hysteresis off/on
    queue_size: int = Field(default=4, ge=1, le=64)
    # Concurrent swap_face workers (1 = sequential, lowest memory). >1 overlaps frames so a
    # GPU is fed while other frames do their CPU work; same output, more RAM/VRAM.
    workers: int = Field(default=1, ge=1, le=16)
    crf: int = Field(default=18, ge=0, le=51)
    preset: Literal["ultrafast", "veryfast", "faster", "fast", "medium", "slow"] = "medium"
    encoder_threads: int = Field(default=2, ge=0, le=64)
    max_frames: int | None = Field(default=None, ge=1)
    # Face restoration per frame costs ~0.3-3 s on CPU; off by default for video.
    enhancement: bool = False
    # Per-frame face-shape morph (needs temporal smoothing work); off by default for video.
    face_shape_morph: bool = False
    # Opt-in per-frame diagnostics (JSON lines: tracking event, detector score, gate score,
    # yaw, mouth ratio, swapped?). Numbers only: no images, landmarks or embeddings.
    frame_log: str | None = None
    # Swap gate: per-frame confidence (detector score, coasting, head yaw, landmark
    # agreement) -> swap strength that fades out in fade_out_frames and back in over
    # fade_in_frames; frames scored 0 are left unswapped (no floating face on profiles,
    # mostly hidden or lost faces). Yaw = 106-landmark yaw proxy (0 frontal, ~1 profile);
    # FFHQ smoke/development swaps hold up to ~0.8 (initial values, see README).
    swap_gate: bool = True
    gate_yaw_start: float = Field(default=0.85, ge=0.0, le=2.0)
    gate_yaw_end: float = Field(default=1.15, ge=0.0, le=2.0)
    gate_coast_frames: int = Field(default=2, ge=0, le=300)  # coasting frames at full strength
    fade_in_frames: int = Field(default=3, ge=1, le=60)
    fade_out_frames: int = Field(default=3, ge=1, le=60)
    # Temporal occluder detection: running clean-face model in face coordinates; skin that
    # suddenly deviates (an object passing over the face) is kept from the target.
    temporal_occlusion: bool = False
    occlusion_threshold: float = Field(default=4.0, gt=0.0)  # deviation (in spreads) to flag
    occlusion_warmup: int = Field(default=5, ge=1, le=300)  # frames that only learn
    occlusion_rate: float = Field(default=0.1, gt=0.0, le=1.0)  # model update per frame
    # A pixel flagged for longer than this is learned again (fast): passing objects last
    # seconds, while a persistent change (head turn, light) must not keep target skin.
    occlusion_max_frames: int = Field(default=45, ge=1, le=10000)

    @model_validator(mode="after")
    def _yaw_ramp_order(self) -> VideoConfig:
        if self.gate_yaw_end < self.gate_yaw_start:
            raise ValueError("gate_yaw_end must be >= gate_yaw_start")
        return self


def read_video_yaml(path: str | os.PathLike[str] | None) -> dict[str, Any]:
    if not path:
        return {}
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    section = data.get("video", {}) if isinstance(data, Mapping) else {}
    if not isinstance(section, Mapping):
        raise ConfigError("video section must be a mapping")
    return dict(section)


def load_video_config(
    config_path: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    **overrides: Any,
) -> VideoConfig:
    """Video settings: overrides > YAML ``video`` section > defaults."""
    environ = os.environ if env is None else env
    path = config_path if config_path is not None else environ.get(ENV_CONFIG_PATH) or None
    if path and not Path(path).is_file():
        raise ConfigError(f"config file not found: {Path(path).name}")
    merged = read_video_yaml(path)
    merged.update({k: v for k, v in overrides.items() if v is not None})
    try:
        return VideoConfig(**merged)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


def _flatten_yaml(data: Mapping[str, Any], origin: str) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for section, values in data.items():
        if section == "video":
            continue  # handled by load_video_config
        if not isinstance(values, Mapping):
            raise ConfigError(f"{origin}: section '{section}' must be a mapping")
        for key, value in values.items():
            target = YAML_MAPPING.get((str(section), str(key)))
            if target is None:
                raise ConfigError(f"{origin}: unknown config key '{section}.{key}'")
            flat[target] = value
    if "_input_size" in flat:
        if "detection_sizes" in flat:
            raise ConfigError(f"{origin}: use either detection.input_size or input_sizes")
        flat["detection_sizes"] = [flat.pop("_input_size")]
    mode = flat.pop("_mode", "image")
    if mode != "image":
        raise ConfigError(f"{origin}: application.mode '{mode}' is not supported (image only)")
    if flat.pop("_preserve_target_resolution", True) is not True:
        raise ConfigError(f"{origin}: swap.preserve_target_resolution must be true")
    return flat


def read_yaml_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and flatten a YAML config file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path.name}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {config_path.name}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ConfigError(f"{config_path.name}: top level must be a mapping")
    return _flatten_yaml(data, config_path.name)


def read_env_config(env: Mapping[str, str]) -> dict[str, Any]:
    """Collect supported LOCALFACESWAP_* overrides from an environment mapping."""
    values: dict[str, Any] = {}
    for env_key, field_name in ENV_MAPPING.items():
        raw = env.get(env_key)
        if raw is not None and raw.strip() != "":
            values[field_name] = raw.strip()
    return values


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err.get("loc", ())) or "config"
        parts.append(f"{loc}: {err.get('msg')}")
    return "; ".join(parts)


def build_config(layers: list[dict[str, Any]]) -> SwapConfig:
    """Merge layers (lowest precedence first) and apply the quality profile preset."""
    explicit: dict[str, Any] = {}
    for layer in layers:
        explicit.update({k: v for k, v in layer.items() if v is not None})

    profile = explicit.get("profile", SwapConfig.model_fields["profile"].default)
    merged: dict[str, Any] = dict(PROFILE_PRESETS.get(str(profile), {}))
    merged.update(explicit)
    try:
        return SwapConfig(**merged)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


def load_config(
    config_path: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    **overrides: Any,
) -> SwapConfig:
    """Load configuration: overrides > env > YAML > profile preset > defaults.

    ``overrides`` with value ``None`` are treated as "not specified".
    """
    environ = os.environ if env is None else env
    path = config_path if config_path is not None else environ.get(ENV_CONFIG_PATH) or None
    yaml_layer = read_yaml_config(path) if path else {}
    return build_config([yaml_layer, read_env_config(environ), overrides])
