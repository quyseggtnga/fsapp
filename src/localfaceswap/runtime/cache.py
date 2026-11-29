"""Model cache directory resolution and integrity checks.

The cache is never populated automatically: no download happens on import, CLI
startup or inference. Assets are placed there manually or with the explicit
``faceswap models download`` command (see models/README.md).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from localfaceswap.exceptions import ModelIntegrityError, ModelLoadError

_CHUNK = 4 * 1024 * 1024


def resolve_cache_dir(cache_dir: str) -> Path:
    """Resolve the cache directory (relative paths are relative to the CWD)."""
    return Path(cache_dir).expanduser().resolve()


def resolve_model_file(cache_dir: Path, relative_path: str) -> Path:
    """Resolve a manifest ``file_path`` safely inside ``cache_dir``."""
    candidate = (cache_dir / relative_path).resolve()
    if cache_dir != candidate and cache_dir not in candidate.parents:
        raise ModelLoadError(f"model path '{relative_path}' escapes the cache directory")
    return candidate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum(path: Path, expected_sha256: str, *, model_id: str) -> str:
    """Verify a file's SHA-256 (fail closed). Returns the actual digest."""
    if not path.is_file():
        raise ModelLoadError(
            f"model '{model_id}' not found in cache (expected file '{path.name}'); "
            "see models/README.md for manual installation"
        )
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ModelIntegrityError(
            f"model '{model_id}' checksum mismatch: expected {expected_sha256[:12]}..., "
            f"got {actual[:12]}..."
        )
    return actual
