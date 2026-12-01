"""License-aware model registry.

Reads the model manifest, resolves model files inside the cache directory, verifies
SHA-256 checksums and enforces the license gate. Everything fails closed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from localfaceswap.exceptions import (
    LicenseValidationError,
    ModelIntegrityError,
    ModelLoadError,
)
from localfaceswap.runtime.cache import resolve_cache_dir, resolve_model_file, verify_checksum

logger = logging.getLogger(__name__)

LicenseStatus = Literal[
    "VERIFIED_COMMERCIAL", "VERIFIED_NON_COMMERCIAL", "UNVERIFIED", "RESTRICTED"
]
ModelRole = Literal[
    "detector",
    "landmarks",
    "identity_encoder",
    "swapper",
    "restoration",
    "segmentation",
    "identity_correction",
    "hand_landmarks",
    "face_mesh",
]

DEFAULT_MANIFEST_RELATIVE = Path("models") / "manifest.yaml"
_LICENSE_WARNED: set[str] = set()  # warn once per process per model


class ModelEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    role: ModelRole
    version: str = Field(min_length=1)
    source: str = Field(min_length=1)
    source_archive_sha256: str | None = None
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    file_path: str = Field(min_length=1)
    # npz: numeric arrays only, loaded without pickle; tflite_task: MediaPipe zip bundle of
    # TFLite models (run with LiteRT, no code execution)
    format: Literal["onnx", "npz", "tflite_task"]
    input_contract: dict[str, Any]
    providers: list[str]
    weights_license: str = Field(min_length=1)
    license_status: LicenseStatus
    research_allowed: bool
    commercial_allowed: bool
    distribution_allowed: bool
    evidence: str = Field(min_length=1)


class ModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1]
    models: list[ModelEntry]


@dataclass(frozen=True)
class VerifyReport:
    model_id: str
    role: str
    file_name: str
    present: bool
    checksum_ok: bool
    license_ok: bool
    license_status: str
    message: str


def resolve_manifest_path(manifest_path: str | None) -> Path:
    """Explicit path > ./models/manifest.yaml > manifest packaged in the wheel."""
    if manifest_path:
        path = Path(manifest_path).expanduser()
        if not path.is_file():
            raise ModelLoadError(f"model manifest not found: {path.name}")
        return path.resolve()
    local = Path.cwd() / DEFAULT_MANIFEST_RELATIVE
    if local.is_file():
        return local.resolve()
    packaged = resources.files("localfaceswap").joinpath("_data/manifest.yaml")
    if packaged.is_file():
        return Path(str(packaged))
    raise ModelLoadError(
        "model manifest not found (set LOCALFACESWAP_MODEL_MANIFEST or models.manifest)"
    )


def load_manifest(path: Path) -> ModelManifest:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ModelLoadError(f"cannot read model manifest '{path.name}': {exc}") from exc
    try:
        manifest = ModelManifest.model_validate(data)
    except ValidationError as exc:
        raise ModelLoadError(f"invalid model manifest '{path.name}': {exc}") from exc
    ids = [m.model_id for m in manifest.models]
    if len(ids) != len(set(ids)):
        raise ModelLoadError(f"duplicate model_id in manifest '{path.name}'")
    return manifest


def check_license(entry: ModelEntry, usage: str) -> None:
    """Raise LicenseValidationError when ``usage`` is not permitted for ``entry``."""
    if usage == "research":
        if not entry.research_allowed:
            raise LicenseValidationError(
                f"model '{entry.model_id}' ({entry.license_status}) is not permitted "
                "for research use"
            )
        return
    if usage == "commercial":
        if not entry.commercial_allowed or entry.license_status != "VERIFIED_COMMERCIAL":
            raise LicenseValidationError(
                f"model '{entry.model_id}' is {entry.license_status} and not verified for "
                "commercial use; see its license evidence before any commercial deployment"
            )
        return
    raise LicenseValidationError(f"unknown license usage '{usage}'")


class ModelRegistry:
    """Resolves and validates model assets declared in the manifest."""

    def __init__(
        self,
        manifest_path: str | None,
        cache_dir: str,
        license_usage: str,
        license_check: bool = True,
    ) -> None:
        self.manifest_path = resolve_manifest_path(manifest_path)
        self.manifest = load_manifest(self.manifest_path)
        self.cache_dir = resolve_cache_dir(cache_dir)
        self.license_usage = license_usage
        self.license_check = license_check
        self._entries = {m.model_id: m for m in self.manifest.models}
        self._verified: dict[str, str] = {}

    def entries(self) -> list[ModelEntry]:
        return list(self.manifest.models)

    def get(self, model_id: str) -> ModelEntry:
        try:
            return self._entries[model_id]
        except KeyError:
            raise ModelLoadError(f"model '{model_id}' is not declared in the manifest") from None

    def file_for(self, entry: ModelEntry) -> Path:
        return resolve_model_file(self.cache_dir, entry.file_path)

    def prepare(self, model_id: str) -> tuple[ModelEntry, Path]:
        """License gate + checksum verification; returns the verified file path."""
        entry = self.get(model_id)
        if self.license_check:
            self._license_gate(entry)
        path = self.file_for(entry)
        if model_id not in self._verified:
            self._verified[model_id] = verify_checksum(path, entry.sha256, model_id=model_id)
        return entry, path

    def _license_gate(self, entry: ModelEntry) -> None:
        check_license(entry, self.license_usage)
        if entry.license_status != "VERIFIED_COMMERCIAL" and entry.model_id not in _LICENSE_WARNED:
            _LICENSE_WARNED.add(entry.model_id)
            logger.warning(
                "model '%s' license status %s: %s",
                entry.model_id,
                entry.license_status,
                entry.weights_license,
            )

    def verify(self, model_id: str) -> VerifyReport:
        entry = self.get(model_id)
        path = self.file_for(entry)
        present = path.is_file()
        checksum_ok = False
        license_ok = True
        messages: list[str] = []
        try:
            if self.license_check:
                check_license(entry, self.license_usage)
        except LicenseValidationError as exc:
            license_ok = False
            messages.append(str(exc))
        if present:
            try:
                verify_checksum(path, entry.sha256, model_id=model_id, remember=False)
                checksum_ok = True
            except ModelIntegrityError as exc:
                messages.append(str(exc))
        else:
            messages.append("file missing from cache")
        return VerifyReport(
            model_id=entry.model_id,
            role=entry.role,
            file_name=entry.file_path,
            present=present,
            checksum_ok=checksum_ok,
            license_ok=license_ok,
            license_status=entry.license_status,
            message="; ".join(messages) if messages else "ok",
        )
