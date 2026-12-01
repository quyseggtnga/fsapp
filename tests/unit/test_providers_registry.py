import hashlib

import pytest
import yaml

from localfaceswap.core.registry import ModelRegistry, check_license, load_manifest
from localfaceswap.exceptions import (
    ConfigError,
    LicenseValidationError,
    ModelIntegrityError,
    ModelLoadError,
    UnsupportedProviderError,
)
from localfaceswap.runtime.cache import resolve_model_file, verify_checksum
from localfaceswap.runtime.providers import select_providers, verify_session_providers


def test_select_providers():
    assert select_providers("cpu") == ["CPUExecutionProvider"]
    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_providers("cuda", available=avail) == avail
    with pytest.raises(UnsupportedProviderError):
        select_providers("cuda", strict=True, available=["CPUExecutionProvider"])
    assert select_providers("cuda", strict=False, available=["CPUExecutionProvider"]) == [
        "CPUExecutionProvider"
    ]
    with pytest.raises(ConfigError):
        select_providers("tpu")


def test_verify_session_providers_strict():
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    with pytest.raises(UnsupportedProviderError):
        verify_session_providers(requested, ["CPUExecutionProvider"], strict=True, model_id="m")
    verify_session_providers(requested, ["CPUExecutionProvider"], strict=False, model_id="m")
    verify_session_providers(requested, requested, strict=True, model_id="m")


def test_repo_manifest_is_valid_and_complete():
    from tests.conftest import MANIFEST

    manifest = load_manifest(MANIFEST)
    ids = {m.model_id for m in manifest.models}
    assert {"scrfd_10g_bnkps", "arcface_w600k_r50", "inswapper_128"} <= ids
    for entry in manifest.models:
        # only verified-commercial weights (e.g. Apache-2.0) may allow commercial use/bundling
        if entry.license_status != "VERIFIED_COMMERCIAL":
            assert entry.commercial_allowed is False and entry.distribution_allowed is False
    hands = next(m for m in manifest.models if m.model_id == "mediapipe_hand_landmarker")
    assert hands.license_status == "VERIFIED_COMMERCIAL" and hands.format == "tflite_task"


def test_checksum_ok_mismatch_missing(tmp_path):
    path = tmp_path / "m.onnx"
    path.write_bytes(b"abc")
    good = hashlib.sha256(b"abc").hexdigest()
    assert verify_checksum(path, good, model_id="m") == good
    with pytest.raises(ModelIntegrityError):
        verify_checksum(path, "0" * 64, model_id="m")
    with pytest.raises(ModelLoadError):
        verify_checksum(tmp_path / "missing.onnx", good, model_id="m")


def test_model_path_cannot_escape_cache(tmp_path):
    with pytest.raises(ModelLoadError):
        resolve_model_file(tmp_path.resolve(), "../outside.onnx")


def test_registry_prepare_and_license_gate(fake_model_env):
    reg = ModelRegistry(str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "research")
    entry, path = reg.prepare("inswapper_128")
    assert path.is_file() and entry.license_status == "RESTRICTED"
    commercial = ModelRegistry(
        str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "commercial"
    )
    with pytest.raises(LicenseValidationError):
        commercial.prepare("inswapper_128")
    with pytest.raises(ModelLoadError):
        reg.get("unknown")


def test_registry_hash_mismatch_fails_closed(fake_model_env):
    (fake_model_env["cache"] / "inswapper_128.onnx").write_bytes(b"tampered")
    reg = ModelRegistry(str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "research")
    with pytest.raises(ModelIntegrityError):
        reg.prepare("inswapper_128")
    report = reg.verify("inswapper_128")
    assert report.present and not report.checksum_ok


def test_invalid_manifest_rejected(tmp_path, fake_model_env):
    data = yaml.safe_load(fake_model_env["manifest"].read_text(encoding="utf-8"))
    del data["models"][0]["weights_license"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="invalid model manifest"):
        load_manifest(bad)
    data["models"][0]["weights_license"] = "x"
    data["models"].append(data["models"][0])
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="duplicate"):
        load_manifest(bad)


def test_check_license_unverified_research_flag(fake_model_env):
    reg = ModelRegistry(str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "research")
    entry = reg.get("inswapper_128").model_copy(update={"research_allowed": False})
    with pytest.raises(LicenseValidationError):
        check_license(entry, "research")


def test_license_check_off_loads_restricted_models_without_warning(fake_model_env, caplog):
    import localfaceswap.core.registry as registry_mod

    registry_mod._LICENSE_WARNED.discard("inswapper_128")
    reg = ModelRegistry(
        str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "commercial", False
    )
    with caplog.at_level("WARNING"):
        entry, path = reg.prepare("inswapper_128")  # RESTRICTED: the gate would refuse it
    assert entry.license_status == "RESTRICTED" and path.is_file()
    assert not [r for r in caplog.records if "license" in r.getMessage()]
    assert reg.verify("inswapper_128").license_ok
    # the default still enforces the gate
    gated = ModelRegistry(
        str(fake_model_env["manifest"]), str(fake_model_env["cache"]), "commercial"
    )
    with pytest.raises(LicenseValidationError):
        gated.prepare("inswapper_128")


def test_checksum_is_remembered_until_the_file_changes(tmp_path, monkeypatch):
    import localfaceswap.runtime.cache as cache_mod

    path = tmp_path / "m.onnx"
    path.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    calls = []
    real = cache_mod.sha256_file
    monkeypatch.setattr(cache_mod, "sha256_file", lambda p: calls.append(p) or real(p))
    assert verify_checksum(path, good, model_id="m") == good
    assert verify_checksum(path, good, model_id="m") == good
    assert len(calls) == 1  # second start: no hashing
    assert verify_checksum(path, good, model_id="m", remember=False) == good
    assert len(calls) == 2  # `models verify` always hashes
    path.write_bytes(b"tampered!")  # size changes -> hashed again, fails closed
    with pytest.raises(ModelIntegrityError):
        verify_checksum(path, good, model_id="m")
