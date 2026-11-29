"""Explicit model download: checksum-verified, atomic, archive-aware, fail closed (no network)."""

import hashlib
import io
import zipfile
from dataclasses import dataclass

import pytest
import yaml
from typer.testing import CliRunner

from localfaceswap import cli
from localfaceswap.api import required_model_ids
from localfaceswap.config import load_config
from localfaceswap.exceptions import ModelIntegrityError, ModelLoadError
from localfaceswap.runtime.download import download_models, is_downloadable


@dataclass(frozen=True)
class Entry:
    model_id: str
    source: str
    sha256: str
    file_path: str
    source_archive_sha256: str | None = None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeWeb:
    """URL -> bytes; records every fetch."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.calls.append(url)
        if url not in self.files:
            raise OSError("404")
        return io.BytesIO(self.files[url])


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_direct_download_is_verified_and_skipped_when_present(tmp_path):
    web = FakeWeb({"https://x.test/m.onnx": b"weights"})
    entry = Entry("m", "https://x.test/m.onnx", _sha(b"weights"), "sub/m.onnx")
    first = download_models([entry], tmp_path, opener=web)
    assert first[0].status == "downloaded"
    assert (tmp_path / "sub/m.onnx").read_bytes() == b"weights"
    second = download_models([entry], tmp_path, opener=web)
    assert second[0].status == "present" and len(web.calls) == 1


def test_checksum_mismatch_leaves_nothing_behind(tmp_path):
    web = FakeWeb({"https://x.test/m.onnx": b"tampered"})
    entry = Entry("m", "https://x.test/m.onnx", _sha(b"weights"), "m.onnx")
    with pytest.raises(ModelIntegrityError):
        download_models([entry], tmp_path, opener=web)
    assert list(tmp_path.iterdir()) == []


def test_archive_is_fetched_once_verified_and_removed(tmp_path):
    archive = _zip({"a.onnx": b"A", "b.onnx": b"B"})
    url = "https://x.test/pack.zip"
    web = FakeWeb({url: archive})
    entries = [
        Entry("a", url + "#a.onnx", _sha(b"A"), "pack/a.onnx", _sha(archive)),
        Entry("b", url + "#b.onnx", _sha(b"B"), "pack/b.onnx", _sha(archive)),
    ]
    results = download_models(entries, tmp_path, opener=web)
    assert [r.status for r in results] == ["downloaded", "downloaded"]
    assert web.calls == [url]
    assert (tmp_path / "pack/b.onnx").read_bytes() == b"B"
    assert not (tmp_path / ".downloads").exists()


def test_archive_without_archive_checksum_or_with_a_wrong_one_is_refused(tmp_path):
    archive = _zip({"a.onnx": b"A"})
    url = "https://x.test/pack.zip"
    web = FakeWeb({url: archive})
    with pytest.raises(ModelLoadError, match="source_archive_sha256"):
        download_models([Entry("a", url + "#a.onnx", _sha(b"A"), "a.onnx")], tmp_path, opener=web)
    with pytest.raises(ModelIntegrityError):
        download_models(
            [Entry("a", url + "#a.onnx", _sha(b"A"), "a.onnx", _sha(b"other"))],
            tmp_path,
            opener=web,
        )
    assert not (tmp_path / "a.onnx").exists()


def test_non_https_and_locally_generated_sources_are_not_fetched(tmp_path):
    web = FakeWeb({})
    entries = [
        Entry("derived", "generated locally: python scripts/x.py", "0" * 64, "d.npz"),
        Entry("plain", "http://x.test/m.onnx", "0" * 64, "m.onnx"),
    ]
    results = download_models(entries, tmp_path, opener=web)
    assert [r.status for r in results] == ["not_downloadable", "not_downloadable"]
    assert web.calls == []
    assert is_downloadable("https://h/f.zip#m") and not is_downloadable("file:///etc/passwd")


def test_paths_cannot_escape_the_cache(tmp_path):
    web = FakeWeb({"https://x.test/m": b"w"})
    with pytest.raises(ModelLoadError, match="escapes"):
        download_models(
            [Entry("m", "https://x.test/m", _sha(b"w"), "../evil")], tmp_path, opener=web
        )


def test_required_models_follow_the_configuration():
    balanced = required_model_ids(load_config(profile="balanced", env={}))
    assert {"scrfd_10g_bnkps", "arcface_w600k_r50", "inswapper_128"} <= set(balanced)
    assert "bisenet_resnet_18" in balanced and "glasses_basis_w600k_r50" in balanced
    fast = required_model_ids(load_config(profile="fast", env={}))
    assert "glasses_basis_w600k_r50" not in fast and "bisenet_resnet_18" not in fast


def test_cli_download_requires_license_acceptance(monkeypatch, fake_model_env):
    monkeypatch.setenv("LOCALFACESWAP_MODEL_MANIFEST", str(fake_model_env["manifest"]))
    monkeypatch.setenv("LOCALFACESWAP_CACHE_DIR", str(fake_model_env["cache"]))
    runner = CliRunner()
    refused = runner.invoke(cli.app, ["models", "download"])
    assert refused.exit_code == 10
    ok = runner.invoke(
        cli.app, ["models", "download", "--accept-license", "research", "--profile", "fast"]
    )
    assert ok.exit_code == 0, ok.output
    assert "present" in ok.output


def test_cli_download_reports_assets_it_cannot_fetch(monkeypatch, fake_model_env):
    data = yaml.safe_load(fake_model_env["manifest"].read_text(encoding="utf-8"))
    basis = next(m for m in data["models"] if m["model_id"] == "glasses_basis_w600k_r50")
    (fake_model_env["cache"] / basis["file_path"]).unlink()
    monkeypatch.setenv("LOCALFACESWAP_MODEL_MANIFEST", str(fake_model_env["manifest"]))
    monkeypatch.setenv("LOCALFACESWAP_CACHE_DIR", str(fake_model_env["cache"]))
    result = CliRunner().invoke(
        cli.app,
        ["models", "download", "--accept-license", "research", "--model", basis["model_id"]],
    )
    assert result.exit_code == 6
    assert "not_downloadable" in result.output
