"""InSwapper 128 backend adapter (research baseline, RESTRICTED weights).

Contract (verified against the ONNX graph):
- input ``target``: float32 [1, 3, 128, 128], RGB in [0, 1], ArcFace template at 128px
- input ``source``: float32 [1, 512], ``normalize(l2norm(arcface) @ emap)``
- output ``output``: float32 [1, 3, 128, 128], RGB in [0, 1]
``emap`` is the graph's last initializer (512 x 512).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from localfaceswap.analysis.alignment import arcface_template
from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.onnx import OnnxSession

CROP_SIZE = 128
EMBEDDING_DIM = 512
TARGET_INPUT = "target"
SOURCE_INPUT = "source"


def load_emap(model_path: Path) -> np.ndarray:
    """Read the identity projection matrix from the ONNX graph (no code execution)."""
    import onnx
    from onnx import numpy_helper

    try:
        model = onnx.load(str(model_path))
        emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
        del model  # release the protobuf (~550 MB) before creating more buffers
    except Exception as exc:
        raise ModelLoadError(f"failed to read emap from InSwapper graph: {exc}") from exc
    if emap.shape != (EMBEDDING_DIM, EMBEDDING_DIM) or not np.all(np.isfinite(emap)):
        raise ModelLoadError(f"InSwapper emap has unexpected shape {emap.shape}")
    return emap


class InSwapperBackend:
    name = "inswapper"
    crop_size = CROP_SIZE
    required_identity_encoder = "arcface_w600k_r50"

    def __init__(
        self,
        model_path: Path,
        model_id: str,
        providers: list[str],
        threads: int = 0,
        strict_provider: bool = True,
    ) -> None:
        self.model_path = model_path
        self.model_id = model_id
        self._requested_providers = providers
        self._threads = threads
        self._strict = strict_provider
        self._session: OnnxSession | None = None
        self._emap: np.ndarray | None = None

    def load(self) -> None:
        if self._session is not None:
            return
        # Read emap first so the ONNX protobuf is released before the ORT session
        # allocates its own copy of the weights (lowers peak RSS during init).
        emap = load_emap(self.model_path)
        session = OnnxSession(
            self.model_path,
            model_id=self.model_id,
            providers=self._requested_providers,
            threads=self._threads,
            strict_provider=self._strict,
        )
        shapes = {spec.name: tuple(spec.shape) for spec in session.inputs}
        expected = {
            TARGET_INPUT: (1, 3, CROP_SIZE, CROP_SIZE),
            SOURCE_INPUT: (1, EMBEDDING_DIM),
        }
        out_shape = tuple(session.outputs[0].shape) if len(session.outputs) == 1 else ()
        if shapes != expected or out_shape != (1, 3, CROP_SIZE, CROP_SIZE):
            raise ModelLoadError(
                f"'{self.model_id}' does not match the InSwapper 128 contract: "
                f"inputs={shapes}, output={out_shape}"
            )
        self._emap = emap
        self._session = session

    @property
    def providers(self) -> list[str]:
        return list(self._session.providers) if self._session else []

    def alignment_template(self) -> np.ndarray:
        return arcface_template(CROP_SIZE)

    def prepare_identity(self, embedding: np.ndarray) -> np.ndarray:
        if self._emap is None:
            raise ModelLoadError("InSwapper backend is not loaded")
        vector = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if vector.shape != (1, EMBEDDING_DIM) or not np.all(np.isfinite(vector)):
            raise InferenceError("source identity must be a finite 512-d embedding")
        latent = vector @ self._emap
        norm = float(np.linalg.norm(latent))
        if norm < 1e-6:
            raise InferenceError("source identity latent has zero norm")
        return (latent / norm).astype(np.float32)

    def prepare_input(
        self, source_identity: np.ndarray, aligned_target: np.ndarray
    ) -> dict[str, np.ndarray]:
        if aligned_target.shape != (CROP_SIZE, CROP_SIZE, 3) or aligned_target.dtype != np.uint8:
            raise InferenceError("InSwapper expects a 128x128x3 uint8 aligned target crop")
        if source_identity.shape != (1, EMBEDDING_DIM):
            raise InferenceError("InSwapper expects a prepared [1, 512] identity latent")
        blob = (aligned_target.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        return {
            TARGET_INPUT: np.ascontiguousarray(blob),
            SOURCE_INPUT: np.ascontiguousarray(source_identity, dtype=np.float32),
        }

    def infer(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        if self._session is None:
            raise ModelLoadError("InSwapper backend is not loaded")
        (output,) = self._session.run(feeds)
        return output

    @staticmethod
    def decode_output(output: np.ndarray) -> np.ndarray:
        if output.shape != (1, 3, CROP_SIZE, CROP_SIZE):
            raise InferenceError(f"InSwapper output has unexpected shape {output.shape}")
        rgb = output[0].transpose(1, 2, 0)
        return np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def swap(self, source_identity: np.ndarray, target_face: np.ndarray) -> np.ndarray:
        return self.decode_output(self.infer(self.prepare_input(source_identity, target_face)))

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
        self._session = None
        self._emap = None
