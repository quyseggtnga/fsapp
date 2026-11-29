"""Benchmark harness (docs/foundation_plan/06).

Records measured values only: anything not measured is ``null`` with a note.
Identity similarity uses the same ArcFace encoder as the swap input, so it is a
*biased* proxy, not an independent identity metric.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from localfaceswap._version import __version__
from localfaceswap.analysis.detection import ScrfdDetector
from localfaceswap.analysis.embedding import ArcFaceEncoder
from localfaceswap.config import SwapConfig
from localfaceswap.exceptions import ConfigError, FaceSwapError

REQUIRED_COLUMNS = {"pair_id", "source", "target"}
MB = 1024.0 * 1024.0


@dataclass(frozen=True)
class BenchmarkPair:
    pair_id: str
    source: Path
    target: Path
    category: str
    source_face_index: int | None
    target_face_index: int | None


def _optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"invalid face index '{value}' in dataset") from None


def read_dataset(path: Path) -> list[BenchmarkPair]:
    """Read a dataset CSV; image paths are relative to the CSV's directory."""
    if not path.is_file():
        raise ConfigError(f"dataset not found: {path.name}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise ConfigError(f"dataset is missing columns: {sorted(missing)}")
        pairs = [
            BenchmarkPair(
                pair_id=row["pair_id"],
                source=(path.parent / row["source"]).resolve(),
                target=(path.parent / row["target"]).resolve(),
                category=(row.get("category") or "uncategorized").strip(),
                source_face_index=_optional_int(row.get("source_face_index")),
                target_face_index=_optional_int(row.get("target_face_index")),
            )
            for row in reader
        ]
    if not pairs:
        raise ConfigError("dataset has no rows")
    return pairs


def latency_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p95": None, "max": None, "min": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(np.max(arr)), 3),
        "min": round(float(np.min(arr)), 3),
    }


class PeakRssSampler:
    """Samples process RSS in a background thread (may miss very short spikes)."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self._proc = psutil.Process()
        self._interval = interval_s
        self._stop = threading.Event()
        self.peak = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            self._stop.wait(self._interval)

    def __enter__(self) -> PeakRssSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._proc.memory_info().rss)


def _package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def capture_environment() -> dict[str, Any]:
    import onnxruntime as ort

    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_mb": round(vm.total / MB, 1),
        "gpu": None,
        "vram_total_mb": None,
        "python": sys.version.split()[0],
        "localfaceswap": __version__,
        "onnxruntime": ort.__version__,
        "onnxruntime_package": "onnxruntime-gpu"
        if _package_version("onnxruntime-gpu")
        else "onnxruntime",
        "available_providers": list(ort.get_available_providers()),
        "numpy": np.__version__,
        "opencv": _package_version("opencv-python-headless"),
        "git_commit": _git_commit(),
    }


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def identity_similarity(
    detector: ScrfdDetector,
    encoder: ArcFaceEncoder,
    source_embedding: np.ndarray,
    result_rgb: np.ndarray,
    target_bbox: tuple[int, int, int, int],
) -> float | None:
    """Cosine similarity between the source embedding and the swapped face."""
    faces = detector.detect(result_rgb)
    if not faces:
        return None
    best = max(faces, key=lambda f: _iou(f.bbox, target_bbox))
    if _iou(best.bbox, target_bbox) < 0.3:
        return None
    emb = encoder.encode(result_rgb, best)
    return round(float(np.dot(source_embedding, emb)), 4)


def _config_for_pair(config: SwapConfig, pair: BenchmarkPair) -> SwapConfig:
    updates: dict[str, Any] = {}
    if pair.source_face_index is not None:
        updates["source_face_index"] = pair.source_face_index
    if pair.target_face_index is not None:
        updates["target_face_index"] = pair.target_face_index
    if updates:
        updates["face_selection"] = "index"
    return config.model_copy(update=updates) if updates else config


def run_benchmark(
    dataset: Path,
    config: SwapConfig,
    *,
    warmup: int = 5,
    repeat: int = 1,
    measure: str = "full",
    save_outputs: Path | None = None,
    compute_identity: bool = True,
) -> dict[str, Any]:
    """Run the benchmark and return the result document (not written to disk)."""
    from localfaceswap.api import FaceSwapper
    from localfaceswap.io.images import load_image

    if measure not in {"full", "in_memory"}:
        raise ConfigError("measure must be 'full' (file-to-file) or 'in_memory'")
    if warmup < 0 or repeat < 1:
        raise ConfigError("warmup must be >= 0 and repeat >= 1")
    pairs = read_dataset(dataset)
    environment = capture_environment()
    proc = psutil.Process()
    baseline_rss = proc.memory_info().rss
    samples: list[dict[str, Any]] = []

    with PeakRssSampler() as sampler:
        init_started = time.perf_counter()
        swapper = FaceSwapper(config)
        init_ms = (time.perf_counter() - init_started) * 1000.0
        after_init_rss = proc.memory_info().rss
        with swapper, tempfile.TemporaryDirectory(prefix="lfs-bench-") as tmp:
            out_root = save_outputs if save_outputs is not None else Path(tmp)
            out_root.mkdir(parents=True, exist_ok=True)

            def run_pair(pair: BenchmarkPair, tag: str) -> dict[str, Any]:
                swapper.config = _config_for_pair(config, pair)
                swapper.pipeline.config = swapper.config
                record: dict[str, Any] = {
                    "pair_id": pair.pair_id,
                    "category": pair.category,
                    "run": tag,
                }
                try:
                    if measure == "full":
                        out = out_root / f"{pair.pair_id}_{tag}.png"
                        result = swapper.swap_image(pair.source, pair.target, out, overwrite=True)
                    else:
                        lim = dict(
                            max_file_bytes=config.max_file_bytes, max_pixels=config.max_image_pixels
                        )
                        src = load_image(pair.source, role="source", **lim).rgb
                        tgt = load_image(pair.target, role="target", **lim).rgb
                        result = swapper.swap_array(src, tgt)
                    record.update(
                        success=True,
                        total_ms=result.processing_time_ms,
                        stages_ms=result.metadata["timings_ms"],
                        warnings=result.metadata["warnings"],
                    )
                    if compute_identity and tag != "warmup":
                        pipe = swapper.pipeline
                        identity = swapper.extract_identity(pair.source)
                        record["identity_similarity"] = identity_similarity(
                            pipe.detector,
                            pipe.encoder,
                            identity.embedding,
                            result.image,
                            tuple(result.metadata["target"]["target_face_bbox"]),
                        )
                except FaceSwapError as exc:
                    record.update(success=False, error_code=exc.code, error=str(exc))
                finally:
                    swapper.config = config
                    swapper.pipeline.config = config
                return record

            warmup_records = []
            first_inference_ms: float | None = None
            for i in range(warmup):
                rec = run_pair(pairs[0], "warmup")
                if i == 0 and rec.get("success"):
                    first_inference_ms = rec["total_ms"]
                warmup_records.append(rec)

            timed_started = time.perf_counter()
            for rep in range(repeat):
                for pair in pairs:
                    samples.append(run_pair(pair, f"r{rep}"))
            timed_elapsed_s = time.perf_counter() - timed_started
        providers = swapper.providers
        models = swapper.models
    final_rss = proc.memory_info().rss

    ok = [s for s in samples if s.get("success")]
    stage_names = sorted({k for s in ok for k in s["stages_ms"]})
    failures: dict[str, int] = {}
    for s in samples:
        if not s.get("success"):
            failures[s["error_code"]] = failures.get(s["error_code"], 0) + 1
    similarities = [
        s["identity_similarity"] for s in ok if s.get("identity_similarity") is not None
    ]
    by_category: dict[str, dict[str, int]] = {}
    for s in samples:
        cat = by_category.setdefault(s["category"], {"samples": 0, "successes": 0})
        cat["samples"] += 1
        cat["successes"] += int(bool(s.get("success")))

    swapper_model = models.get("inswapper_128") or next(iter(models.values()))
    dataset_bytes = dataset.read_bytes()
    return {
        "benchmark_id": f"{config.backend}-{config.device}-{time.strftime('%Y%m%dT%H%M%S')}",
        "status": "measured",
        "backend": config.backend,
        "precision": "fp32",
        "provider": providers[0] if providers else None,
        "model_hash": swapper_model["sha256"],
        "models": models,
        "dataset": dataset.name,
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "samples": len(samples),
        "pairs": len(pairs),
        "repeat": repeat,
        "warmup_iterations": warmup,
        "measure": "file_to_file" if measure == "full" else "in_memory",
        "cold_start_ms": {
            "model_initialization": round(init_ms, 3),
            "first_inference": first_inference_ms,
        },
        "latency_ms": latency_stats([s["total_ms"] for s in ok]),
        "stage_latency_ms": {
            name: latency_stats([s["stages_ms"][name] for s in ok if name in s["stages_ms"]])
            for name in stage_names
        },
        "throughput_images_per_s": round(len(ok) / timed_elapsed_s, 4)
        if timed_elapsed_s > 0
        else None,
        "memory": {
            "baseline_rss_mb": round(baseline_rss / MB, 1),
            "after_init_rss_mb": round(after_init_rss / MB, 1),
            "peak_ram_mb": round(sampler.peak / MB, 1),
            "final_rss_mb": round(final_rss / MB, 1),
            "peak_vram_mb": None,
            "vram_note": "NOT MEASURED (no GPU monitoring in this run)",
        },
        "quality": {
            "identity_similarity_mean": round(float(np.mean(similarities)), 4)
            if similarities
            else None,
            "identity_similarity_p50": round(float(np.median(similarities)), 4)
            if similarities
            else None,
            "identity_encoder_note": (
                "same ArcFace encoder as the swap input (biased proxy, not independent)"
            ),
            "human_realism_mean": None,
            "human_realism_note": "NOT EVALUATED (requires blinded human rating)",
        },
        "success_rate": round(len(ok) / len(samples), 4) if samples else None,
        "failures": failures,
        "by_category": by_category,
        "environment": environment,
        "config_hash": config.config_hash(),
        "config": json.loads(config.model_dump_json()),
        "per_sample": samples,
        "warmup": warmup_records,
    }


def write_report(report: dict[str, Any], output: Path) -> tuple[Path, Path]:
    """Write the JSON report and a per-sample CSV next to it (atomic replace)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output.with_suffix(".samples.csv")
    for path, payload in (
        (output, json.dumps(report, indent=2).encode("utf-8")),
        (csv_path, _samples_csv(report["per_sample"]).encode("utf-8")),
    ):
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".lfs-tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            os.replace(tmp, path)
        except OSError:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    return output, csv_path


def _samples_csv(samples: list[dict[str, Any]]) -> str:
    stage_names = sorted({k for s in samples for k in s.get("stages_ms", {})})
    fields = [
        "pair_id",
        "category",
        "run",
        "success",
        "error_code",
        "total_ms",
        "identity_similarity",
    ]
    fields += [f"{n}_ms" for n in stage_names]
    lines: list[list[str]] = [fields]
    for s in samples:
        row = [str(s.get(f, "")) if s.get(f) is not None else "" for f in fields[:7]]
        row += [str(s.get("stages_ms", {}).get(n, "")) for n in stage_names]
        lines.append(row)
    from io import StringIO

    buf = StringIO()
    csv.writer(buf, lineterminator="\n").writerows(lines)
    return buf.getvalue()
