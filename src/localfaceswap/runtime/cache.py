"""Model cache directory resolution and integrity checks.

The cache is never populated automatically: no download happens on import, CLI
startup or inference. Assets are placed there manually or with the explicit
``faceswap models download`` command (see models/README.md).
"""

from __future__ import annotations

import hashlib
import json
import os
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


def _stamp_path(path: Path) -> Path:
    return path.with_name(path.name + ".verified")


def _stamp(path: Path) -> dict[str, int]:
    st = path.stat()
    return {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}


def verify_checksum(
    path: Path, expected_sha256: str, *, model_id: str, remember: bool = True
) -> str:
    """Verify a file's SHA-256 (fail closed). Returns the actual digest.

    ``remember``: a successful check is stored next to the file (``<file>.verified``: size,
    mtime, digest); later checks of the unchanged file (same size and mtime) skip the
    ~1 GB of hashing at every start. Any change to the file re-hashes it. ``remember=False``
    always hashes (``faceswap models verify``).
    """
    if not path.is_file():
        raise ModelLoadError(
            f"model '{model_id}' not found in cache (expected file '{path.name}'); "
            "see models/README.md for manual installation"
        )
    stamp_file = _stamp_path(path)
    if remember:
        try:
            saved = json.loads(stamp_file.read_text(encoding="utf-8"))
            if saved.get("sha256", "").lower() == expected_sha256.lower() and {
                k: saved.get(k) for k in ("size", "mtime_ns")
            } == _stamp(path):
                return str(saved["sha256"])
        except (OSError, ValueError, AttributeError):
            pass
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ModelIntegrityError(
            f"model '{model_id}' checksum mismatch: expected {expected_sha256[:12]}..., "
            f"got {actual[:12]}..."
        )
    try:  # best effort (read-only caches simply hash every time)
        tmp = stamp_file.with_name(stamp_file.name + ".tmp")
        tmp.write_text(json.dumps({"sha256": actual, **_stamp(path)}), encoding="utf-8")
        os.replace(tmp, stamp_file)
    except OSError:
        pass
    return actual
