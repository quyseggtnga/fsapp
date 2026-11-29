"""Shared fixtures. All images here are synthetic; no real faces are committed."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from localfaceswap.analysis.alignment import arcface_template
from localfaceswap.types import DetectedFace

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "models" / "manifest.yaml"


def synthetic_image(height: int = 480, width: int = 640, seed: int = 0) -> np.ndarray:
    """Smooth gradient + mild noise RGB uint8 image."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    base = np.stack(
        [x / width * 200 + 20, y / height * 200 + 20, (x + y) / (width + height) * 150 + 50], -1
    )
    noise = rng.normal(0, 3, base.shape)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def face_at(cx: float, cy: float, scale: float, conf: float = 0.9) -> DetectedFace:
    """A DetectedFace whose landmarks follow the ArcFace template around (cx, cy)."""
    tpl = arcface_template(112) - 56.0
    lm = (tpl * scale + np.array([cx, cy])).astype(np.float32)
    half = 56.0 * scale
    bbox = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return DetectedFace(bbox=bbox, landmarks=lm, confidence=conf)


@pytest.fixture
def rgb_image() -> np.ndarray:
    return synthetic_image()


@pytest.fixture
def fake_model_env(tmp_path: Path) -> dict[str, Path]:
    """A manifest + cache with tiny fake model files (valid checksums, not real ONNX)."""
    cache = tmp_path / "cache"
    cache.mkdir()
    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    for entry in data["models"]:
        path = cache / entry["file_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"fake-{entry['model_id']}".encode()
        path.write_bytes(payload)
        entry["sha256"] = hashlib.sha256(payload).hexdigest()
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    return {"manifest": manifest, "cache": cache}


def _real_cache_dir() -> Path:
    return Path(os.environ.get("LOCALFACESWAP_CACHE_DIR", REPO_ROOT / ".cache" / "models"))


def real_models_present() -> bool:
    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    cache = _real_cache_dir()
    return all((cache / m["file_path"]).is_file() for m in data["models"])


@pytest.fixture
def face_images() -> dict[str, Path]:
    folder = os.environ.get("LOCALFACESWAP_TEST_IMAGES")
    if not folder:
        pytest.skip("set LOCALFACESWAP_TEST_IMAGES to a folder with consented source.*/target.*")
    root = Path(folder)
    found = {}
    for role in ("source", "target"):
        matches = sorted(root.glob(f"{role}.*"))
        if not matches:
            pytest.skip(f"no {role}.* image in LOCALFACESWAP_TEST_IMAGES")
        found[role] = matches[0]
    return found
