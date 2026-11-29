import json

import pytest
from typer.testing import CliRunner

from localfaceswap import cli
from localfaceswap.exceptions import (
    FaceNotFoundError,
    InferenceError,
    InvalidImageError,
    LicenseValidationError,
    ModelLoadError,
    OutputWriteError,
    UnsupportedProviderError,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console():
    """Avoid Rich wrapping table cells at the runner's default 80 columns."""
    old = cli.console.width, cli.err_console.width
    cli.console.width = cli.err_console.width = 250
    yield
    cli.console.width, cli.err_console.width = old


def test_help_and_version():
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("swap", "inspect", "doctor", "models", "benchmark", "version"):
        assert command in result.output
    assert "localfaceswap" in runner.invoke(cli.app, ["version"]).output


def test_swap_missing_required_args_is_usage_error():
    assert runner.invoke(cli.app, ["swap", "--source", "a.png"]).exit_code == 2


def test_invalid_bool_option_maps_to_2(tmp_path):
    result = runner.invoke(
        cli.app,
        [
            "swap",
            "--source",
            "a",
            "--target",
            "b",
            "--output",
            str(tmp_path / "o.png"),
            "--color-match",
            "maybe",
        ],
    )
    assert result.exit_code == 2


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (InvalidImageError("x"), 3),
        (FaceNotFoundError("x"), 4),
        (ModelLoadError("x"), 6),
        (UnsupportedProviderError("x"), 7),
        (InferenceError("x"), 8),
        (OutputWriteError("x"), 9),
        (LicenseValidationError("x"), 10),
    ],
)
def test_error_to_exit_code_mapping(monkeypatch, tmp_path, error, code):
    class Boom:
        def __init__(self, config):
            raise error

    monkeypatch.setattr("localfaceswap.api.FaceSwapper", Boom)
    result = runner.invoke(
        cli.app, ["swap", "--source", "a", "--target", "b", "--output", str(tmp_path / "o.png")]
    )
    assert result.exit_code == code
    assert error.code in result.output


@pytest.mark.parametrize(("flags", "expected"), [([], True), (["--no-overwrite"], False)])
def test_swap_overwrites_existing_output_by_default(monkeypatch, tmp_path, flags, expected):
    seen = {}

    class Engine:
        def __init__(self, config):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def swap_image(self, source, target, output, *, overwrite):
            seen["overwrite"] = overwrite
            raise OutputWriteError("stop")

    monkeypatch.setattr("localfaceswap.api.FaceSwapper", Engine)
    out = tmp_path / "o.png"
    out.write_bytes(b"old")
    runner.invoke(cli.app, ["swap", "--source", "a", "--target", "b", "--output", str(out), *flags])
    assert seen["overwrite"] is expected


def test_overwrite_is_the_default_everywhere():
    import inspect

    from localfaceswap import api
    from localfaceswap.video import processing

    funcs = [
        api.FaceSwapper.swap_image,
        api.FaceSwapper.swap_batch,
        api.FaceSwapper.swap_video,
        api.swap_image,
        processing.swap_video,
        cli.swap,
        cli.video,
    ]
    for fn in funcs:
        assert inspect.signature(fn).parameters["overwrite"].default is True, fn.__qualname__


def test_overwrite_replaces_existing_image_atomically(tmp_path):
    import numpy as np

    from localfaceswap.io.images import write_image_atomic

    out = tmp_path / "o.png"
    out.write_bytes(b"old")
    write_image_atomic(np.zeros((4, 4, 3), np.uint8), out, overwrite=True)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert [p.name for p in tmp_path.iterdir()] == ["o.png"]  # no temp files left


def test_unexpected_error_hides_traceback(monkeypatch, tmp_path):
    class Boom:
        def __init__(self, config):
            raise RuntimeError("secret/path/leak")

    monkeypatch.setattr("localfaceswap.api.FaceSwapper", Boom)
    result = runner.invoke(
        cli.app, ["swap", "--source", "a", "--target", "b", "--output", str(tmp_path / "o.png")]
    )
    assert result.exit_code == 1
    assert "secret/path/leak" not in result.output and "Traceback" not in result.output


def test_models_list_and_verify_with_fake_assets(monkeypatch, fake_model_env):
    monkeypatch.setenv("LOCALFACESWAP_MODEL_MANIFEST", str(fake_model_env["manifest"]))
    monkeypatch.setenv("LOCALFACESWAP_CACHE_DIR", str(fake_model_env["cache"]))
    listed = runner.invoke(cli.app, ["models", "list"])
    assert listed.exit_code == 0 and "inswapper_128" in listed.output
    assert runner.invoke(cli.app, ["models", "verify"]).exit_code == 0
    (fake_model_env["cache"] / "inswapper_128.onnx").write_bytes(b"tampered")
    assert runner.invoke(cli.app, ["models", "verify"]).exit_code == 6
    monkeypatch.setenv("LOCALFACESWAP_LICENSE_USAGE", "commercial")
    assert (
        runner.invoke(cli.app, ["models", "verify", "--model", "scrfd_10g_bnkps"]).exit_code == 10
    )


def test_doctor_runs_and_reports(monkeypatch, fake_model_env, tmp_path):
    monkeypatch.setenv("LOCALFACESWAP_MODEL_MANIFEST", str(fake_model_env["manifest"]))
    monkeypatch.setenv("LOCALFACESWAP_CACHE_DIR", str(fake_model_env["cache"]))
    result = runner.invoke(cli.app, ["doctor", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "onnxruntime" in result.output and "inswapper_128" in result.output


def test_doctor_cuda_unavailable(monkeypatch, fake_model_env, tmp_path):
    from localfaceswap.runtime import providers

    monkeypatch.setenv("LOCALFACESWAP_MODEL_MANIFEST", str(fake_model_env["manifest"]))
    monkeypatch.setenv("LOCALFACESWAP_CACHE_DIR", str(fake_model_env["cache"]))
    monkeypatch.setattr(providers, "available_providers", lambda: ["CPUExecutionProvider"])
    result = runner.invoke(cli.app, ["doctor", "--device", "cuda", "--output-dir", str(tmp_path)])
    assert result.exit_code == 7


def test_inspect_json_output(monkeypatch, tmp_path):
    report = {"image_width": 10, "image_height": 5, "faces": []}
    monkeypatch.setattr("localfaceswap.api.inspect_image", lambda image, cfg: report)
    out = tmp_path / "faces.json"
    result = runner.invoke(cli.app, ["inspect", "--image", "x.png", "--output", str(out)])
    assert result.exit_code == 0
    assert json.loads(out.read_text(encoding="utf-8")) == report
