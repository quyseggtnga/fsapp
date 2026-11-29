"""Glasses identity correction: asset contract, excess-only removal, config wiring."""

from __future__ import annotations

import numpy as np
import pytest

from localfaceswap.analysis.glasses_identity import GlassesIdentityCorrector
from localfaceswap.config import SwapConfig, load_config
from localfaceswap.exceptions import ConfigError, ModelLoadError

CONTRACT = {"encoder": "arcface_w600k_r50", "directions": 2}


def _basis(tmp_path, basis=None, mu=None, name="basis.npz"):
    rng = np.random.default_rng(0)
    if basis is None:
        q, _ = np.linalg.qr(rng.normal(size=(512, 2)))
        basis = q.T.astype(np.float32)
    mu = np.zeros(2, np.float32) if mu is None else mu
    path = tmp_path / name
    np.savez(path, basis=basis, mu=mu)
    return path, basis


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_removes_only_the_excess_along_the_basis(tmp_path):
    path, basis = _basis(tmp_path, mu=np.array([0.05, 0.05], np.float32))
    corr = GlassesIdentityCorrector(
        path, model_id="b", encoder_id="arcface_w600k_r50", contract=CONTRACT
    )
    rng = np.random.default_rng(1)
    identity = rng.normal(size=512)
    identity -= basis.T @ (basis @ identity)  # orthogonal to the glasses directions
    identity = _unit(identity)
    with_glasses = _unit(identity + 0.4 * basis[0])
    out, info = corr.correct(with_glasses, 1.0)
    assert info["applied"] is True
    assert float(out @ identity) > float(with_glasses @ identity)
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5
    # projection pulled back to the clean mean, not beyond
    pulled = with_glasses - (float(basis[0] @ with_glasses) - 0.05) * basis[0]
    assert float(basis[0] @ out) == pytest.approx(0.05 / np.linalg.norm(pulled), abs=1e-5)


def test_face_at_or_below_clean_mean_is_unchanged(tmp_path):
    path, basis = _basis(tmp_path, mu=np.array([0.5, 0.5], np.float32))
    corr = GlassesIdentityCorrector(
        path, model_id="b", encoder_id="arcface_w600k_r50", contract=CONTRACT
    )
    e = _unit(np.random.default_rng(2).normal(size=512))
    out, info = corr.correct(e, 2.0)
    assert info["applied"] is False
    assert np.allclose(out, e, atol=1e-6)


def test_contract_violations_fail_closed(tmp_path):
    path, _ = _basis(tmp_path)
    with pytest.raises(ModelLoadError):  # built for another encoder
        GlassesIdentityCorrector(path, model_id="b", encoder_id="other", contract=CONTRACT)
    with pytest.raises(ModelLoadError):  # wrong number of directions
        GlassesIdentityCorrector(
            path,
            model_id="b",
            encoder_id="arcface_w600k_r50",
            contract={**CONTRACT, "directions": 3},
        )
    bad, _ = _basis(tmp_path, basis=np.ones((2, 512), np.float32), name="bad.npz")
    with pytest.raises(ModelLoadError):  # not orthonormal
        GlassesIdentityCorrector(
            bad, model_id="b", encoder_id="arcface_w600k_r50", contract=CONTRACT
        )
    pickled = tmp_path / "pickled.npz"
    np.savez(pickled, basis=np.array([object()], dtype=object), mu=np.zeros(2))
    with pytest.raises(ModelLoadError):  # object arrays need pickle: refused
        GlassesIdentityCorrector(
            pickled, model_id="b", encoder_id="arcface_w600k_r50", contract=CONTRACT
        )


def test_config_presets_and_dependency_on_source_analysis():
    assert load_config(env={}, profile="balanced").glasses_correction > 0
    assert load_config(env={}, profile="fast").glasses_correction == 0
    assert SwapConfig().glasses_correction == 0
    from localfaceswap.core.pipeline import SwapPipeline

    cfg = SwapConfig(
        glasses_correction=2.0,
        source_cleanup="off",
        mask_mode="ellipse",
        mouth_mask=False,
        edge_guard="off",
    )
    with pytest.raises(ConfigError):
        SwapPipeline(cfg, None, None, None)  # type: ignore[arg-type]
