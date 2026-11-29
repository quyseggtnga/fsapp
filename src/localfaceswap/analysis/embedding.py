"""ArcFace identity encoder adapter (InsightFace ``w600k_r50``)."""

from __future__ import annotations

import numpy as np

from localfaceswap.analysis.alignment import align_face, arcface_template
from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.onnx import OnnxSession
from localfaceswap.types import DetectedFace

CROP_SIZE = 112
INPUT_MEAN = 127.5
INPUT_STD = 127.5
EMBEDDING_DIM = 512


class ArcFaceEncoder:
    """Extracts L2-normalized 512-d identity embeddings."""

    def __init__(self, session: OnnxSession) -> None:
        shape = session.inputs[0].shape if session.inputs else ()
        out_shape = session.outputs[0].shape if session.outputs else ()
        if (
            len(session.inputs) != 1
            or len(shape) != 4
            or tuple(shape[1:]) != (3, CROP_SIZE, CROP_SIZE)
            or len(out_shape) != 2
            or out_shape[1] != EMBEDDING_DIM
        ):
            raise ModelLoadError(
                f"identity encoder '{session.model_id}' does not match the ArcFace 112/512 contract"
            )
        self.session = session
        self.model_id = session.model_id
        self.template = arcface_template(CROP_SIZE)

    def encode_aligned(self, crop_rgb: np.ndarray) -> np.ndarray:
        if crop_rgb.shape != (CROP_SIZE, CROP_SIZE, 3):
            raise InferenceError("identity encoder expects a 112x112x3 aligned crop")
        blob = ((crop_rgb.astype(np.float32) - INPUT_MEAN) / INPUT_STD).transpose(2, 0, 1)[None]
        (embedding,) = self.session.run({self.session.input_names[0]: np.ascontiguousarray(blob)})
        vector = embedding.reshape(-1).astype(np.float32)
        if vector.shape != (EMBEDDING_DIM,):
            raise InferenceError("identity embedding has an unexpected shape")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm < 1e-6:
            raise InferenceError("identity embedding has an invalid norm")
        return vector / norm

    def encode(self, image_rgb: np.ndarray, face: DetectedFace) -> np.ndarray:
        aligned = align_face(image_rgb, face.landmarks, self.template, CROP_SIZE)
        return self.encode_aligned(aligned.crop)
