"""Public Python API.

Example::

    from localfaceswap import FaceSwapper, SwapConfig

    with FaceSwapper(SwapConfig(backend="inswapper", device="cpu")) as swapper:
        result = swapper.swap_image("source.jpg", "target.jpg", output="result.png")

Images passed as arrays must be RGB uint8 HxWx3; they are never modified in place.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from localfaceswap.analysis.detection import ScrfdDetector
from localfaceswap.analysis.embedding import ArcFaceEncoder
from localfaceswap.analysis.face_mesh import FaceMesh3D
from localfaceswap.analysis.glasses_identity import GlassesIdentityCorrector
from localfaceswap.analysis.hands import HandLandmarker
from localfaceswap.analysis.landmarks import Landmark106Detector
from localfaceswap.analysis.parsing import FaceParser
from localfaceswap.backends import get_backend_spec
from localfaceswap.backends.base import FaceSwapBackend
from localfaceswap.config import SwapConfig, VideoConfig, load_config, load_video_config
from localfaceswap.core.pipeline import (
    SourceIdentity,
    StageTimer,
    SwapPipeline,
    needs_face_mesh,
    needs_landmarks,
    needs_parser,
)
from localfaceswap.core.registry import ModelEntry, ModelRegistry
from localfaceswap.exceptions import FaceSwapError, ModelLoadError
from localfaceswap.io.images import (
    load_image,
    prepare_output_path,
    validate_rgb_array,
    write_image_atomic,
)
from localfaceswap.processing.restoration import FaceRestorer
from localfaceswap.runtime.onnx import OnnxSession
from localfaceswap.runtime.providers import select_providers
from localfaceswap.types import ImageData, SwapResult

logger = logging.getLogger(__name__)

DETECTOR_MODEL_ID = "scrfd_10g_bnkps"
LANDMARK_MODEL_ID = "landmark_2d106"
PARSER_MODEL_ID = "bisenet_resnet_18"
GLASSES_BASIS_MODEL_ID = "glasses_basis_w600k_r50"
HAND_MODEL_ID = "mediapipe_hand_landmarker"
FACE_MESH_MODEL_ID = "mediapipe_face_landmarker"

ImageInput = str | os.PathLike[str] | np.ndarray


def required_model_ids(config: SwapConfig) -> list[str]:
    """Model IDs that ``FaceSwapper(config)`` loads (used e.g. by ``faceswap models download``)."""
    spec = get_backend_spec(config.backend)
    ids = [DETECTOR_MODEL_ID, spec.identity_encoder_model_id, spec.swapper_model_id]
    if needs_landmarks(config):
        ids.append(LANDMARK_MODEL_ID)
    if config.enhancement:
        ids.append(config.enhancement_model)
    if needs_parser(config):
        ids.append(PARSER_MODEL_ID)
    if config.glasses_correction > 0:
        ids.append(GLASSES_BASIS_MODEL_ID)
    if config.hand_protection:
        ids.append(HAND_MODEL_ID)
    if needs_face_mesh(config):
        ids.append(FACE_MESH_MODEL_ID)
    return ids


def _model_info(entry: ModelEntry) -> dict[str, Any]:
    return {
        "version": entry.version,
        "sha256": entry.sha256,
        "license_status": entry.license_status,
        "commercial_allowed": entry.commercial_allowed,
    }


def build_detector(
    config: SwapConfig, registry: ModelRegistry, providers: list[str]
) -> ScrfdDetector:
    _, path = registry.prepare(DETECTOR_MODEL_ID)
    session = OnnxSession(
        path,
        model_id=DETECTOR_MODEL_ID,
        providers=providers,
        threads=config.threads,
        strict_provider=config.strict_provider,
    )
    return ScrfdDetector(
        session,
        input_sizes=config.detection_sizes,
        threshold=config.detection_threshold,
        nms_threshold=config.nms_threshold,
        fallback_threshold=config.detection_fallback_threshold,
    )


class FaceSwapper:
    """Face swap engine. Loads and verifies models once; reuse it for many images."""

    def __init__(self, config: SwapConfig | None = None) -> None:
        self.config = config if config is not None else SwapConfig()
        started = time.perf_counter()
        self._closed = False
        self._backend: FaceSwapBackend | None = None
        cfg = self.config
        spec = get_backend_spec(cfg.backend)
        self.registry = ModelRegistry(
            cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check
        )
        providers = select_providers(cfg.device, strict=cfg.strict_provider)

        det_entry = self.registry.get(DETECTOR_MODEL_ID)
        enc_entry, enc_path = self.registry.prepare(spec.identity_encoder_model_id)
        swp_entry, swp_path = self.registry.prepare(spec.swapper_model_id)
        entries = [det_entry, enc_entry, swp_entry]
        required = swp_entry.input_contract.get("requires_identity_encoder")
        if required is not None and required != enc_entry.model_id:
            raise ModelLoadError(
                f"swapper '{swp_entry.model_id}' requires encoder '{required}', "
                f"got '{enc_entry.model_id}'"
            )
        try:
            detector = build_detector(cfg, self.registry, providers)
            encoder = ArcFaceEncoder(
                OnnxSession(
                    enc_path,
                    model_id=enc_entry.model_id,
                    providers=providers,
                    threads=cfg.threads,
                    strict_provider=cfg.strict_provider,
                )
            )
            backend = spec.factory(
                swp_path, swp_entry.model_id, providers, cfg.threads, cfg.strict_provider
            )
            self._backend = backend
            if backend.required_identity_encoder != enc_entry.model_id:
                raise ModelLoadError(
                    f"backend '{spec.name}' requires encoder '{backend.required_identity_encoder}'"
                )
            backend.load()
            landmarker = None
            if needs_landmarks(cfg):
                entry, path = self.registry.prepare(LANDMARK_MODEL_ID)
                entries.append(entry)
                landmarker = Landmark106Detector(self._session(path, entry.model_id, providers))
            restorer = None
            if cfg.enhancement:
                entry, path = self.registry.prepare(cfg.enhancement_model)
                entries.append(entry)
                contract = entry.input_contract
                restorer = FaceRestorer(
                    self._session(path, entry.model_id, providers),
                    size=int(contract["size"]),
                    template=str(contract["template"]),
                    blend=cfg.enhancement_blend,
                )
            parser = None
            if needs_parser(cfg):
                entry, path = self.registry.prepare(PARSER_MODEL_ID)
                entries.append(entry)
                parser = FaceParser(self._session(path, entry.model_id, providers))
            glasses = None
            if cfg.glasses_correction > 0:
                entry, path = self.registry.prepare(GLASSES_BASIS_MODEL_ID)
                entries.append(entry)
                glasses = GlassesIdentityCorrector(
                    path,
                    model_id=entry.model_id,
                    encoder_id=enc_entry.model_id,
                    contract=entry.input_contract,
                )
            hands = None
            if cfg.hand_protection:
                entry, path = self.registry.prepare(HAND_MODEL_ID)
                entries.append(entry)
                hands = HandLandmarker(str(path))
            mesh = None
            if needs_face_mesh(cfg):
                entry, path = self.registry.prepare(FACE_MESH_MODEL_ID)
                entries.append(entry)
                mesh = FaceMesh3D(str(path))
        except Exception:
            self.close()
            raise
        self._providers_requested = providers
        self._entries = entries
        self._pipeline = SwapPipeline(
            cfg, detector, encoder, backend, landmarker, parser, restorer, glasses, hands, mesh
        )
        self.providers = backend.providers
        self.models = {m.model_id: _model_info(m) for m in entries}
        self.research_only = any(m.license_status != "VERIFIED_COMMERCIAL" for m in entries)
        self.init_time_ms = round((time.perf_counter() - started) * 1000.0, 3)
        logger.info(
            json.dumps(
                {
                    "event": "engine_initialized",
                    "backend": spec.name,
                    "provider": self.providers[0] if self.providers else None,
                    "init_ms": self.init_time_ms,
                }
            )
        )

    def _session(self, path: Path, model_id: str, providers: list[str]) -> OnnxSession:
        return OnnxSession(
            path,
            model_id=model_id,
            providers=providers,
            threads=self.config.threads,
            strict_provider=self.config.strict_provider,
        )

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def from_config(
        cls, path: str | os.PathLike[str] | None = None, **overrides: Any
    ) -> FaceSwapper:
        return cls(load_config(path, **overrides))

    def __enter__(self) -> FaceSwapper:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        pipeline = getattr(self, "_pipeline", None)
        if pipeline is not None:
            pipeline.detector.session.close()
            pipeline.encoder.session.close()
            if pipeline.landmarker is not None:
                pipeline.landmarker.session.close()
            if pipeline.parser is not None:
                pipeline.parser.session.close()
            if pipeline.restorer is not None:
                pipeline.restorer.session.close()
        if self._backend is not None:
            self._backend.close()

    def _ensure_open(self) -> SwapPipeline:
        if self._closed:
            raise FaceSwapError("FaceSwapper is closed")
        return self._pipeline

    @property
    def pipeline(self) -> SwapPipeline:
        return self._ensure_open()

    # ------------------------------------------------------------------ helpers
    def _load(self, image: ImageInput, role: str) -> ImageData:
        cfg = self.config
        if isinstance(image, np.ndarray):
            rgb = validate_rgb_array(image, role=f"{role} array", max_pixels=cfg.max_image_pixels)
            return ImageData(rgb=rgb, source_format="array")
        return load_image(
            image, max_file_bytes=cfg.max_file_bytes, max_pixels=cfg.max_image_pixels, role=role
        )

    def extract_identity(self, source: ImageInput) -> SourceIdentity:
        """Detect, select and encode the source face once (reusable across targets)."""
        pipeline = self._ensure_open()
        timer = StageTimer()
        with timer.stage("image_load"):
            src = self._load(source, "source")
        return pipeline.extract_identity(src.rgb, timer)

    def _build_result(
        self,
        image: np.ndarray,
        output_path: Path | None,
        started: float,
        timer: StageTimer,
        identity: SourceIdentity,
        target: ImageData,
        target_meta: dict[str, Any],
    ) -> SwapResult:
        total_ms = round((time.perf_counter() - started) * 1000.0, 3)
        warnings = list(identity.warnings) + list(target_meta.pop("warnings", []))
        if target.had_alpha:
            warnings.append("target_alpha_channel_dropped")
        metadata: dict[str, Any] = {
            "backend": self.config.backend,
            "device": self.config.device,
            "providers": self.providers,
            "models": self.models,
            "license_usage": self.config.license_usage,
            "research_only": self.research_only,
            "config_hash": self.config.config_hash(),
            "source": {
                "face_index": identity.face_index,
                "num_faces": identity.num_faces,
                "face_bbox": list(identity.face_bbox),
                "face_confidence": identity.confidence,
                **({"cleanup": identity.cleanup} if identity.cleanup is not None else {}),
            },
            "target": target_meta,
            "image": {
                "width": target.width,
                "height": target.height,
                "exif_transposed": target.exif_transposed,
            },
            "timings_ms": dict(timer.timings),
            "total_ms": total_ms,
            "warnings": warnings,
            "success": True,
        }
        logger.info(
            json.dumps(
                {
                    "event": "swap_completed",
                    "backend": self.config.backend,
                    "provider": self.providers[0] if self.providers else None,
                    "total_ms": total_ms,
                    **{f"{k}_ms": v for k, v in timer.timings.items()},
                    "success": True,
                }
            )
        )
        return SwapResult(
            image=image,
            output_path=str(output_path) if output_path is not None else None,
            processing_time_ms=total_ms,
            metadata=metadata,
        )

    def _swap_one(
        self,
        identity: SourceIdentity,
        target: ImageInput,
        output: str | os.PathLike[str] | None,
        overwrite: bool,
        timer: StageTimer,
        started: float,
    ) -> SwapResult:
        pipeline = self._ensure_open()
        out_path = prepare_output_path(output, overwrite=overwrite) if output is not None else None
        with timer.stage("image_load"):
            tgt = self._load(target, "target")
        swapped = pipeline.swap_target(identity, tgt.rgb, timer)
        if out_path is not None:
            with timer.stage("output_encoding"):
                write_image_atomic(
                    swapped.image,
                    out_path,
                    overwrite=overwrite,
                    provenance=self.config.provenance_metadata,
                )
        return self._build_result(
            swapped.image, out_path, started, timer, identity, tgt, swapped.metadata
        )

    # ------------------------------------------------------------------ public API
    def swap_image(
        self,
        source: ImageInput,
        target: ImageInput,
        output: str | os.PathLike[str] | None = None,
        *,
        overwrite: bool = True,
    ) -> SwapResult:
        """Swap ``source`` identity onto ``target``; optionally write ``output`` atomically."""
        pipeline = self._ensure_open()
        started = time.perf_counter()
        timer = StageTimer()
        if output is not None:
            prepare_output_path(output, overwrite=overwrite)
        with timer.stage("image_load"):
            src = self._load(source, "source")
        identity = pipeline.extract_identity(src.rgb, timer)
        del src
        return self._swap_one(identity, target, output, overwrite, timer, started)

    def swap_array(self, source_rgb: np.ndarray, target_rgb: np.ndarray) -> SwapResult:
        """In-memory swap of RGB uint8 arrays. Returns a new array of the target size."""
        return self.swap_image(source_rgb, target_rgb)

    def swap_batch(
        self,
        source: ImageInput,
        targets: Iterable[ImageInput],
        output_dir: str | os.PathLike[str] | None = None,
        *,
        overwrite: bool = True,
    ) -> Iterator[SwapResult]:
        """Swap one source onto many targets; the source identity is encoded once.

        Results are yielded one at a time (targets are not held in memory together).
        Output files are named ``<target stem>_swapped.<output_format>``.
        """
        identity = self.extract_identity(source)
        out_dir = Path(output_dir) if output_dir is not None else None
        for i, target in enumerate(targets):
            started = time.perf_counter()
            timer = StageTimer()
            output = None
            if out_dir is not None:
                stem = (
                    Path(target).stem if not isinstance(target, np.ndarray) else f"target_{i:04d}"
                )
                output = out_dir / f"{stem}_swapped.{self.config.output_format}"
            yield self._swap_one(identity, target, output, overwrite, timer, started)

    def require_landmarker(self) -> Landmark106Detector:
        """106-point model (loaded lazily when the image config did not need it)."""
        pipeline = self._ensure_open()
        if pipeline.landmarker is None:
            entry, path = self.registry.prepare(LANDMARK_MODEL_ID)
            pipeline.landmarker = Landmark106Detector(
                self._session(path, entry.model_id, self._providers_requested)
            )
            self._entries.append(entry)
            self.models[entry.model_id] = _model_info(entry)
        return pipeline.landmarker

    def swap_video(
        self,
        source: ImageInput,
        input_video: str | os.PathLike[str],
        output_video: str | os.PathLike[str],
        *,
        video_config: VideoConfig | None = None,
        overwrite: bool = True,
        progress: Any = None,
    ) -> Any:
        """Swap the source identity onto the selected person throughout a video.

        Requires the ``video`` extra (PyAV). Returns a ``VideoResult``. Audio streams are
        copied unchanged; timestamps (including variable frame rate) are preserved.
        """
        from localfaceswap.video.processing import swap_video

        return swap_video(
            self,
            source,
            input_video,
            output_video,
            video_config or load_video_config(),
            overwrite=overwrite,
            progress=progress,
        )

    def inspect(self, image: ImageInput) -> dict[str, Any]:
        pipeline = self._ensure_open()
        data = self._load(image, "image")
        return _inspect_report(data, pipeline.detect(data.rgb))


def _inspect_report(data: ImageData, faces: list[Any]) -> dict[str, Any]:
    """Face report without embeddings or image content."""
    return {
        "image_width": data.width,
        "image_height": data.height,
        "faces": [
            {
                "index": i,
                "bbox": list(face.bbox),
                "confidence": round(face.confidence, 4),
            }
            for i, face in enumerate(faces)
        ],
    }


def inspect_image(image: ImageInput, config: SwapConfig | None = None) -> dict[str, Any]:
    """Detect faces and report indices/bboxes/confidences; loads only the detector."""
    from localfaceswap.core.selection import sort_faces

    cfg = config if config is not None else SwapConfig()
    registry = ModelRegistry(cfg.manifest_path, cfg.cache_dir, cfg.license_usage, cfg.license_check)
    providers = select_providers(cfg.device, strict=cfg.strict_provider)
    detector = build_detector(cfg, registry, providers)
    try:
        if isinstance(image, np.ndarray):
            data = ImageData(
                rgb=validate_rgb_array(image, role="image", max_pixels=cfg.max_image_pixels)
            )
        else:
            data = load_image(
                image,
                max_file_bytes=cfg.max_file_bytes,
                max_pixels=cfg.max_image_pixels,
                role="image",
            )
        return _inspect_report(data, sort_faces(detector.detect(data.rgb)))
    finally:
        detector.session.close()


def swap_image(
    source: ImageInput,
    target: ImageInput,
    output: str | os.PathLike[str] | None = None,
    *,
    config: SwapConfig | None = None,
    overwrite: bool = True,
) -> SwapResult:
    """One-shot convenience wrapper (loads models per call; prefer FaceSwapper for reuse)."""
    with FaceSwapper(config) as swapper:
        return swapper.swap_image(source, target, output, overwrite=overwrite)


def swap_array(
    source_rgb: np.ndarray, target_rgb: np.ndarray, *, config: SwapConfig | None = None
) -> SwapResult:
    """One-shot in-memory convenience wrapper."""
    with FaceSwapper(config) as swapper:
        return swapper.swap_array(source_rgb, target_rgb)
