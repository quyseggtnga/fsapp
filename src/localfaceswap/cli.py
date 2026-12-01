"""``faceswap`` command line interface.

The CLI only parses/validates arguments, calls the public API and maps typed errors
to exit codes (docs/foundation_plan/03 section 9). It contains no pipeline logic.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
import tempfile
from collections.abc import Callable
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from localfaceswap._version import __version__
from localfaceswap.config import SwapConfig, load_config
from localfaceswap.exceptions import (
    ConfigError,
    FaceSwapError,
    LicenseValidationError,
    ModelLoadError,
    UnsupportedProviderError,
)

app = typer.Typer(
    name="faceswap",
    help="Local, offline-first face swap engine (research prototype; see model licenses).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
models_app = typer.Typer(help="Model registry: list and verify model assets.", no_args_is_help=True)
app.add_typer(models_app, name="models")

console = Console()
err_console = Console(stderr=True)
T = TypeVar("T")

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", "-c", help="YAML config file (see configs/).")
]
DeviceOpt = Annotated[str | None, typer.Option("--device", help="cpu | cuda")]
BackendOpt = Annotated[str | None, typer.Option("--backend", help="Swap backend (inswapper).")]
LogLevelOpt = Annotated[str | None, typer.Option("--log-level", help="DEBUG|INFO|WARNING|ERROR")]


def _parse_bool(value: str | None, name: str) -> bool | None:
    if value is None:
        return None
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "on"}:
        return True
    if lowered in {"false", "0", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false, got '{value}'")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _run(action: Callable[[], T], *, debug: bool = False) -> T:
    """Execute ``action`` and translate errors into exit codes (no stack traces)."""
    try:
        return action()
    except FaceSwapError as exc:
        err_console.print(f"[bold red]error[/] {escape(f'[{exc.code}] {exc}')}")
        raise typer.Exit(exc.exit_code) from None
    except typer.Exit:
        raise
    except Exception as exc:
        if debug:
            raise
        err_console.print(
            f"[bold red]internal error[/] {type(exc).__name__} (rerun with --log-level DEBUG)"
        )
        raise typer.Exit(1) from None


def _config(config: Path | None, **overrides: Any) -> SwapConfig:
    cfg = load_config(config, **overrides)
    _setup_logging(cfg.log_level)
    return cfg


@app.command()
def swap(
    source: Annotated[Path, typer.Option("--source", help="Source image (identity).")],
    target: Annotated[Path, typer.Option("--target", help="Target image.")],
    output: Annotated[Path, typer.Option("--output", help="Output image (.png/.jpg).")],
    backend: BackendOpt = None,
    device: DeviceOpt = None,
    source_face_index: Annotated[int | None, typer.Option("--source-face-index")] = None,
    target_face_index: Annotated[int | None, typer.Option("--target-face-index")] = None,
    face_selection: Annotated[
        str | None, typer.Option("--face-selection", help="index | largest | center")
    ] = None,
    profile: Annotated[str | None, typer.Option("--profile", help="fast | balanced")] = None,
    mask: Annotated[str | None, typer.Option("--mask", help="soft | ellipse")] = None,
    color_match: Annotated[str | None, typer.Option("--color-match", help="true | false")] = None,
    enhance: Annotated[str | None, typer.Option("--enhance", help="true | false")] = None,
    threads: Annotated[int | None, typer.Option("--threads", help="0 = runtime default")] = None,
    strict_provider: Annotated[
        str | None, typer.Option("--strict-provider", help="true | false")
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Replace an existing --output file (default); --no-overwrite refuses instead.",
        ),
    ] = True,
    debug_dir: Annotated[
        Path | None, typer.Option("--debug-dir", help="Opt-in: save aligned/swapped crops here.")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print result metadata as JSON.")
    ] = False,
    config: ConfigOpt = None,
    log_level: LogLevelOpt = None,
) -> None:
    """Swap the source face identity onto the target image."""
    from localfaceswap.api import FaceSwapper

    def action() -> None:
        explicit_index = source_face_index is not None or target_face_index is not None
        if explicit_index and face_selection not in (None, "index"):
            raise ConfigError("face indices require --face-selection index")
        cfg = _config(
            config,
            backend=backend,
            device=device,
            source_face_index=source_face_index,
            target_face_index=target_face_index,
            face_selection="index" if explicit_index else face_selection,
            profile=profile,
            mask_mode=mask,
            color_matching=_parse_bool(color_match, "--color-match"),
            enhancement=_parse_bool(enhance, "--enhance"),
            threads=threads,
            strict_provider=_parse_bool(strict_provider, "--strict-provider"),
            debug_dir=str(debug_dir) if debug_dir else None,
            log_level=log_level,
        )
        with FaceSwapper(cfg) as engine:
            result = engine.swap_image(source, target, output, overwrite=overwrite)
        if json_output:
            console.print_json(json.dumps(result.metadata))
            return
        meta = result.metadata
        console.print(f"Output: {result.output_path}")
        provider = meta["providers"][0] if meta["providers"] else "-"
        console.print(
            f"Provider: {provider} | total {result.processing_time_ms:.1f} ms | "
            f"target faces {meta['target']['target_num_faces']}"
        )
        table = Table("stage", "ms", title="Stage timings")
        for name, ms in meta["timings_ms"].items():
            table.add_row(name, f"{ms:.1f}")
        console.print(table)
        if meta["research_only"]:
            err_console.print(
                "[yellow]note[/] models are licensed for non-commercial research only "
                "(see docs/licenses/)."
            )
        for warning in meta["warnings"]:
            err_console.print(f"[yellow]warning[/] {warning}")

    _run(action, debug=(log_level or "").upper() == "DEBUG")


@app.command()
def inspect(
    image: Annotated[Path, typer.Option("--image", help="Image to analyze.")],
    output: Annotated[Path | None, typer.Option("--output", help="Write JSON report here.")] = None,
    device: DeviceOpt = None,
    config: ConfigOpt = None,
    log_level: LogLevelOpt = None,
) -> None:
    """Detect faces and report indices, boxes and confidences (no embeddings)."""
    from localfaceswap.api import inspect_image

    def action() -> None:
        cfg = _config(config, device=device, log_level=log_level)
        report = inspect_image(image, cfg)
        payload = json.dumps(report, indent=2)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(payload + "\n", encoding="utf-8")
            console.print(f"Report: {output}")
        console.print_json(payload)

    _run(action, debug=(log_level or "").upper() == "DEBUG")


def _pkg(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


@app.command()
def doctor(
    output_dir: Annotated[
        Path, typer.Option("--output-dir", help="Directory to check for write access.")
    ] = Path("."),
    device: DeviceOpt = None,
    config: ConfigOpt = None,
    log_level: LogLevelOpt = None,
) -> None:
    """Check Python, ONNX Runtime, providers, models, licenses and output access."""
    checks: list[tuple[str, str, str]] = []
    exit_code = 0

    def record(name: str, status: str, detail: str, code: int = 0) -> None:
        nonlocal exit_code
        checks.append((name, status, detail))
        if status == "FAIL" and exit_code == 0:
            exit_code = code or 1

    def action() -> None:
        cfg = _config(config, device=device, log_level=log_level)
        py = platform.python_version()
        record(
            "python",
            "OK" if sys.version_info >= (3, 10) else "FAIL",
            f"{py} (3.11 is the plan baseline)",
            2,
        )
        ort_cpu, ort_gpu = _pkg("onnxruntime"), _pkg("onnxruntime-gpu")
        if ort_cpu and ort_gpu:
            record("onnxruntime", "FAIL", "both onnxruntime and onnxruntime-gpu installed", 7)
        elif not (ort_cpu or ort_gpu):
            record("onnxruntime", "FAIL", "not installed (install the 'cpu' or 'cuda' extra)", 7)
        else:
            record("onnxruntime", "OK", f"{'onnxruntime-gpu ' + ort_gpu if ort_gpu else ort_cpu}")
        for name in ("numpy", "opencv-python-headless", "Pillow", "onnx", "pydantic"):
            version = _pkg(name)
            record(name, "OK" if version else "FAIL", version or "missing", 2)

        if ort_cpu or ort_gpu:
            from localfaceswap.runtime.providers import available_providers, select_providers

            avail = available_providers()
            record("providers", "OK", ", ".join(avail))
            try:
                chosen = select_providers(cfg.device, strict=cfg.strict_provider, available=avail)
                record(f"device '{cfg.device}'", "OK", " > ".join(chosen))
            except UnsupportedProviderError as exc:
                record(f"device '{cfg.device}'", "FAIL", str(exc), exc.exit_code)

        try:
            from localfaceswap.core.registry import ModelRegistry

            registry = ModelRegistry(
                cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check
            )
            record("manifest", "OK", str(registry.manifest_path))
            record(
                "model cache",
                "OK" if registry.cache_dir.is_dir() else "FAIL",
                str(registry.cache_dir),
                6,
            )
            for entry in registry.entries():
                report = registry.verify(entry.model_id)
                if not report.license_ok:
                    record(
                        f"model {entry.model_id}",
                        "FAIL",
                        report.message,
                        LicenseValidationError.exit_code,
                    )
                elif not (report.present and report.checksum_ok):
                    record(
                        f"model {entry.model_id}", "FAIL", report.message, ModelLoadError.exit_code
                    )
                else:
                    record(
                        f"model {entry.model_id}",
                        "OK",
                        f"sha256 ok | {entry.license_status} | usage={cfg.license_usage}",
                    )
        except ModelLoadError as exc:
            record("manifest", "FAIL", str(exc), exc.exit_code)

        av_version = _pkg("av")
        if av_version:
            import av

            record(
                "video (PyAV/FFmpeg)", "OK", f"PyAV {av_version}, FFmpeg {av.ffmpeg_version_info}"
            )
        else:
            record("video (PyAV/FFmpeg)", "SKIP", "install the 'video' extra for `faceswap video`")
        litert_version = _pkg("ai-edge-litert")
        if litert_version:
            record("hands (LiteRT)", "OK", f"ai-edge-litert {litert_version}")
        else:
            record(
                "hands (LiteRT)",
                "SKIP",
                "install the 'hands' extra for quality.hand_protection (profile high)",
            )
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".lfs-probe-"):
                pass
            record("output dir", "OK", f"writable: {output_dir.resolve()}")
        except OSError:
            record("output dir", "FAIL", f"not writable: {output_dir}", 9)

        table = Table("check", "status", "detail", title=f"localfaceswap {__version__} doctor")
        colors = {"OK": "green", "FAIL": "red", "SKIP": "yellow"}
        for name, status, detail in checks:
            table.add_row(name, f"[{colors[status]}]{status}[/]", detail)
        console.print(table)

    _run(action)
    raise typer.Exit(exit_code)


@models_app.command("list")
def models_list(config: ConfigOpt = None) -> None:
    """List models declared in the manifest with license status and presence."""
    from localfaceswap.core.registry import ModelRegistry

    def action() -> None:
        cfg = _config(config)
        registry = ModelRegistry(
            cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check
        )
        table = Table(
            "model_id", "role", "version", "present", "license", "commercial", "distribution"
        )
        for entry in registry.entries():
            present = registry.file_for(entry).is_file()
            table.add_row(
                entry.model_id,
                entry.role,
                entry.version,
                "yes" if present else "no",
                entry.license_status,
                str(entry.commercial_allowed).lower(),
                str(entry.distribution_allowed).lower(),
            )
        console.print(table)
        console.print(f"manifest: {registry.manifest_path}\ncache: {registry.cache_dir}")

    _run(action)


@models_app.command("verify")
def models_verify(
    model: Annotated[str | None, typer.Option("--model", help="Verify one model_id only.")] = None,
    config: ConfigOpt = None,
) -> None:
    """Verify SHA-256 checksums and the license gate (fails closed)."""
    from localfaceswap.core.registry import ModelRegistry

    def action() -> int:
        cfg = _config(config)
        registry = ModelRegistry(
            cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check
        )
        ids = [model] if model else [e.model_id for e in registry.entries()]
        code = 0
        table = Table("model_id", "present", "sha256", "license gate", "detail")
        for model_id in ids:
            r = registry.verify(model_id)
            table.add_row(
                r.model_id,
                "yes" if r.present else "no",
                "ok" if r.checksum_ok else "FAIL",
                f"ok ({r.license_status})" if r.license_ok else "FAIL",
                r.message,
            )
            if code == 0 and not r.license_ok:
                code = LicenseValidationError.exit_code
            elif code == 0 and not (r.present and r.checksum_ok):
                code = ModelLoadError.exit_code
        console.print(table)
        return code

    raise typer.Exit(_run(action))


@models_app.command("download")
def models_download(
    accept_license: Annotated[
        str | None,
        typer.Option(
            "--accept-license",
            help="Required: 'research' = you have read docs/licenses/ and will use the "
            "weights for non-commercial research only.",
        ),
    ] = None,
    model: Annotated[
        list[str] | None,
        typer.Option(
            "--model",
            help="model_id to download (repeatable). Default: the models the configuration needs.",
        ),
    ] = None,
    all_models: Annotated[
        bool, typer.Option("--all", help="Download every downloadable model in the manifest.")
    ] = False,
    profile: Annotated[str | None, typer.Option("--profile", help="fast | balanced")] = None,
    keep_archives: Annotated[
        bool, typer.Option("--keep-archives", help="Keep downloaded archives in the cache.")
    ] = False,
    config: ConfigOpt = None,
) -> None:
    """Download model weights from the manifest sources into the cache (SHA-256 verified).

    Explicit only: nothing is ever downloaded on import, startup or inference.
    """
    from localfaceswap.api import required_model_ids
    from localfaceswap.core.registry import ModelRegistry, check_license
    from localfaceswap.runtime.download import download_models

    def action() -> int:
        cfg = _config(config, profile=profile)
        if cfg.license_check and (accept_license != "research" or cfg.license_usage != "research"):
            raise LicenseValidationError(
                "model weights are non-commercial research only (see docs/licenses/); "
                "rerun with --accept-license research and models.license_usage: research"
            )
        registry = ModelRegistry(
            cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check
        )
        if all_models:
            entries = registry.entries()
        else:
            entries = [registry.get(m) for m in (model or required_model_ids(cfg))]
        for entry in entries:
            if cfg.license_check:
                check_license(entry, cfg.license_usage)
        console.print(f"cache: {registry.cache_dir}")
        results = download_models(
            entries,
            registry.cache_dir,
            keep_archives=keep_archives,
            on_start=lambda model_id: console.print(f"downloading {model_id} ..."),
        )
        table = Table("model_id", "status", "license", "detail")
        code = 0
        by_id = {e.model_id: e for e in entries}
        for r in results:
            detail = r.detail
            if r.status == "not_downloadable":
                code = ModelLoadError.exit_code
                detail = f"{r.detail}; place the file at {r.path} yourself (see models/README.md)"
            table.add_row(r.model_id, r.status, by_id[r.model_id].license_status, detail)
        console.print(table)
        return code

    raise typer.Exit(_run(action))


@app.command()
def benchmark(
    dataset: Annotated[
        Path, typer.Option("--dataset", help="Dataset CSV (pair_id,source,target,...).")
    ],
    output: Annotated[Path, typer.Option("--output", help="Result JSON path.")],
    backend: BackendOpt = None,
    device: DeviceOpt = None,
    profile: Annotated[str | None, typer.Option("--profile", help="fast | balanced")] = None,
    measure: Annotated[
        str, typer.Option("--measure", help="full (file-to-file) | in_memory")
    ] = "full",
    warmup: Annotated[int, typer.Option("--warmup", help="Warmup iterations (not timed).")] = 5,
    repeat: Annotated[int, typer.Option("--repeat", help="Timed passes over the dataset.")] = 1,
    threads: Annotated[int | None, typer.Option("--threads")] = None,
    save_outputs: Annotated[
        Path | None, typer.Option("--save-outputs", help="Keep swapped images in this folder.")
    ] = None,
    identity: Annotated[
        bool, typer.Option("--identity/--no-identity", help="Compute identity similarity proxy.")
    ] = True,
    config: ConfigOpt = None,
    log_level: LogLevelOpt = None,
) -> None:
    """Run the benchmark harness and write JSON + per-sample CSV metrics."""
    from localfaceswap.core.benchmark import run_benchmark, write_report

    def action() -> None:
        cfg = _config(
            config,
            backend=backend,
            device=device,
            profile=profile,
            threads=threads,
            log_level=log_level or "WARNING",
        )
        report = run_benchmark(
            dataset,
            cfg,
            warmup=warmup,
            repeat=repeat,
            measure=measure,
            save_outputs=save_outputs,
            compute_identity=identity,
        )
        json_path, csv_path = write_report(report, output)
        lat = report["latency_ms"]
        console.print(f"Report: {json_path}\nSamples: {csv_path}")
        console.print(
            f"samples={report['samples']} success_rate={report['success_rate']} "
            f"p50={lat['p50']} ms p95={lat['p95']} ms peak_ram={report['memory']['peak_ram_mb']} MB"
        )

    _run(action, debug=(log_level or "").upper() == "DEBUG")


@app.command()
def video(
    source: Annotated[Path, typer.Option("--source", help="Source image (identity).")],
    input_video: Annotated[Path, typer.Option("--input", help="Input video.")],
    output: Annotated[Path, typer.Option("--output", help="Output video (.mp4/.mkv/.mov).")],
    backend: BackendOpt = None,
    device: DeviceOpt = None,
    target_face_index: Annotated[
        int | None, typer.Option("--target-face-index", help="Person to track (first frame).")
    ] = None,
    face_selection: Annotated[
        str | None, typer.Option("--face-selection", help="index | largest | center")
    ] = None,
    profile: Annotated[str | None, typer.Option("--profile", help="fast | balanced")] = None,
    tracking: Annotated[
        str | None, typer.Option("--tracking", help="true | false (false = detect every frame)")
    ] = None,
    detection_interval: Annotated[int | None, typer.Option("--detection-interval")] = None,
    crf: Annotated[int | None, typer.Option("--crf", help="H.264 quality (lower = better)")] = None,
    max_frames: Annotated[int | None, typer.Option("--max-frames")] = None,
    workers: Annotated[
        int | None,
        typer.Option(
            "--workers", help="Concurrent swap workers (1 = sequential; 2-4 to keep a GPU busy)."
        ),
    ] = None,
    threads: Annotated[int | None, typer.Option("--threads")] = None,
    frame_log: Annotated[
        Path | None,
        typer.Option(
            "--frame-log",
            help="Write per-frame diagnostics (JSON lines, numbers only) to this file.",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            "--overwrite/--no-overwrite",
            help="Replace an existing --output file (default); --no-overwrite refuses instead.",
        ),
    ] = True,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print result metadata as JSON.")
    ] = False,
    config: ConfigOpt = None,
    log_level: LogLevelOpt = None,
) -> None:
    """Swap the source identity onto one tracked person throughout a video."""
    from localfaceswap.api import FaceSwapper
    from localfaceswap.config import load_video_config

    def action() -> None:
        cfg = _config(
            config,
            backend=backend,
            device=device,
            target_face_index=target_face_index,
            face_selection="index" if target_face_index is not None else face_selection,
            profile=profile,
            threads=threads,
            log_level=log_level,
        )
        use_tracking = _parse_bool(tracking, "--tracking")
        interval = 1 if use_tracking is False else detection_interval
        vcfg = load_video_config(
            config,
            detection_interval=interval,
            crf=crf,
            max_frames=max_frames,
            workers=workers,
            frame_log=str(frame_log) if frame_log else None,
        )
        with FaceSwapper(cfg) as engine, console.status("processing video...") as status:

            def progress(done: int, total: int | None) -> None:
                status.update(f"processing video... {done}/{total or '?'} frames")

            result = engine.swap_video(
                source, input_video, output, video_config=vcfg, overwrite=overwrite,
                progress=progress,
            )  # fmt: skip
        meta = result.metadata
        if json_output:
            console.print_json(json.dumps(meta, default=str))
            return
        console.print(f"Output: {result.output_path}")
        console.print(
            f"frames {result.frames} | swapped {result.swapped_frames} | "
            f"{meta['effective_fps']} fps | events {meta['events']}"
        )
        if meta["frame_errors"]:
            err_console.print(f"[yellow]warning[/] frames kept unchanged: {meta['frame_errors']}")
        if meta["research_only"]:
            err_console.print(
                "[yellow]note[/] models are licensed for non-commercial research only."
            )

    _run(action, debug=(log_level or "").upper() == "DEBUG")


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"localfaceswap {__version__}")


def main() -> None:  # pragma: no cover - convenience for `python -m`
    app(prog_name="faceswap")


if __name__ == "__main__":  # pragma: no cover
    main()
