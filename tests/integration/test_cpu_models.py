"""CPU integration tests with the real model assets (skipped when not installed)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import psutil
import pytest
from PIL import Image

from localfaceswap import FaceSwapper, inspect_image
from localfaceswap.config import SwapConfig
from localfaceswap.exceptions import (
    FaceNotFoundError,
    InvalidImageError,
    LicenseValidationError,
    UnsupportedProviderError,
)
from tests.conftest import MANIFEST, _real_cache_dir, real_models_present, synthetic_image

pytestmark = pytest.mark.models


def test_import_has_no_side_effects():
    code = "import sys, localfaceswap; print('onnxruntime' in sys.modules, 'onnx' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"


@pytest.fixture(scope="module")
def real_config_module():
    if not real_models_present():
        pytest.skip("model assets not installed")
    return SwapConfig(manifest_path=str(MANIFEST), cache_dir=str(_real_cache_dir()))


@pytest.fixture(scope="module")
def engine(real_config_module):
    with FaceSwapper(real_config_module) as eng:
        yield eng


def test_engine_uses_cpu_provider(engine):
    assert engine.providers[0] == "CPUExecutionProvider"
    assert engine.research_only is True


def test_no_face_image_raises(engine):
    with pytest.raises(FaceNotFoundError):
        engine.swap_array(synthetic_image(seed=1), synthetic_image(seed=2))


def test_corrupt_file_raises(engine, tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    with pytest.raises(InvalidImageError):
        engine.swap_image(bad, bad)


def test_commercial_usage_rejected(real_config_module):
    with pytest.raises(LicenseValidationError):
        FaceSwapper(real_config_module.model_copy(update={"license_usage": "commercial"}))


def test_cuda_strict_without_cuda(real_config_module):
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("CUDA available; strict-failure path not applicable")
    with pytest.raises(UnsupportedProviderError):
        FaceSwapper(real_config_module.model_copy(update={"device": "cuda"}))


@pytest.mark.faces
def test_end_to_end_swap(engine, face_images, tmp_path):
    source = np.asarray(Image.open(face_images["source"]).convert("RGB"))
    target = np.asarray(Image.open(face_images["target"]).convert("RGB"))
    source_before, target_before = source.copy(), target.copy()
    result = engine.swap_array(source, target)
    assert result.image.shape == target.shape and result.image.dtype == np.uint8
    assert np.array_equal(source, source_before) and np.array_equal(target, target_before)
    x0, y0, x1, y1 = result.metadata["target"]["face_roi"]
    outside = np.ones(target.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(result.image[outside], target[outside])
    assert "embedding" not in str(result.metadata).lower()

    out = engine.swap_image(face_images["source"], face_images["target"], tmp_path / "r.png")
    assert out.output_path and Image.open(out.output_path).size == (
        target.shape[1],
        target.shape[0],
    )
    report = inspect_image(face_images["target"], engine.config)
    assert report["faces"] and "embedding" not in str(report)


@pytest.mark.faces
def test_repeated_batch_memory_is_bounded(engine, face_images, tmp_path):
    proc = psutil.Process()
    targets = [face_images["target"]] * 3
    list(engine.swap_batch(face_images["source"], targets, tmp_path, overwrite=True))
    baseline = proc.memory_info().rss
    for _ in range(3):
        for _ in engine.swap_batch(face_images["source"], targets, tmp_path, overwrite=True):
            pass
    growth_mb = (proc.memory_info().rss - baseline) / 1024 / 1024
    assert growth_mb < 150, f"RSS grew by {growth_mb:.1f} MB over 9 swaps"
