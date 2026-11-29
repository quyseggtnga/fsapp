"""Typed errors for localfaceswap.

Every error carries a stable ``code`` (machine readable) and the CLI ``exit_code``
documented in ``docs/foundation_plan/03_cli_mvp_implementation_plan.md`` section 9.
Messages must never contain image content, embeddings or full user paths.
"""

from __future__ import annotations


class FaceSwapError(Exception):
    """Base class for all localfaceswap errors."""

    code: str = "faceswap_error"
    exit_code: int = 1


class ConfigError(FaceSwapError):
    """Invalid configuration or arguments."""

    code = "invalid_config"
    exit_code = 2


class InvalidImageError(FaceSwapError):
    """Input image is missing, unreadable, unsupported or exceeds limits."""

    code = "invalid_image"
    exit_code = 3


class InvalidVideoError(InvalidImageError):
    """Input video is missing, unreadable, unsupported or exceeds limits."""

    code = "invalid_video"


class FaceNotFoundError(FaceSwapError):
    """No (valid) face found in an image."""

    code = "face_not_found"
    exit_code = 4


class FaceSelectionError(FaceSwapError):
    """Face selection could not be resolved."""

    code = "invalid_face_selection"
    exit_code = 5


class AmbiguousFaceError(FaceSelectionError):
    """Selection rule cannot pick a single face deterministically."""

    code = "ambiguous_face"


class InvalidFaceSelectionError(FaceSelectionError):
    """Requested face index is out of range or the selection mode is invalid."""

    code = "invalid_face_index"


class ModelLoadError(FaceSwapError):
    """Model file missing, manifest invalid, or session creation failed."""

    code = "model_load_failed"
    exit_code = 6


class ModelIntegrityError(ModelLoadError):
    """Model checksum does not match the manifest."""

    code = "model_hash_mismatch"


class UnsupportedProviderError(FaceSwapError):
    """Requested execution provider/device is unavailable."""

    code = "provider_unavailable"
    exit_code = 7


class InferenceError(FaceSwapError):
    """Model inference failed or produced an invalid tensor."""

    code = "inference_failed"
    exit_code = 8


class QualityCheckError(FaceSwapError):
    """Output failed validation (shape, NaN, unexpected background change...)."""

    code = "quality_check_failed"
    exit_code = 8


class OutputWriteError(FaceSwapError):
    """Output could not be encoded or written."""

    code = "output_write_failed"
    exit_code = 9


class LicenseValidationError(FaceSwapError):
    """Model license metadata does not permit the requested usage."""

    code = "license_validation_failed"
    exit_code = 10


__all__ = [
    "AmbiguousFaceError",
    "ConfigError",
    "FaceNotFoundError",
    "FaceSelectionError",
    "FaceSwapError",
    "InferenceError",
    "InvalidFaceSelectionError",
    "InvalidImageError",
    "InvalidVideoError",
    "LicenseValidationError",
    "ModelIntegrityError",
    "ModelLoadError",
    "OutputWriteError",
    "QualityCheckError",
    "UnsupportedProviderError",
]
