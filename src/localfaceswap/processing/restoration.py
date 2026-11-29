"""Optional face restoration after composition (GPEN / GFPGAN ONNX adapters).

InSwapper generates a 128 px face that is upscaled to the real face size, which looks
soft next to the sharp target. Restoration runs on the *composited* face (so swapped
skin, lips and the target's inner mouth get the same treatment), is blended with the
unrestored face (``blend``) to limit identity drift, and is pasted back only inside the
landmark face mask. The inner mouth is protected again afterwards because restorers tend
to hallucinate teeth on tongues/dark mouth interiors.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from localfaceswap.analysis.alignment import align_face, apply_affine, arcface_template
from localfaceswap.analysis.landmarks import EYEBROWS_106, JAW_CONTOUR_106
from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.processing.blending import AlphaComposer, warped_roi
from localfaceswap.processing.colors import lock_tone
from localfaceswap.processing.masks import landmark_mask
from localfaceswap.processing.skin import guard_mask
from localfaceswap.runtime.onnx import OnnxSession
from localfaceswap.types import DetectedFace

TONE_LOCK_FRACTION = 0.03  # low-pass scale for the tone lock (fraction of the crop size)

# FFHQ alignment template (normalized), as used by GPEN/GFPGAN 512 models.
FFHQ_512_TEMPLATE = np.array(
    [
        [0.37691676, 0.46864664],
        [0.62285697, 0.46912813],
        [0.50123859, 0.61331904],
        [0.39308822, 0.72541100],
        [0.61150205, 0.72490465],
    ],
    dtype=np.float32,
)


def restoration_template(name: str, size: int) -> np.ndarray:
    if name == "ffhq_512":
        return FFHQ_512_TEMPLATE * size
    if name == "arcface_128_x2":
        return arcface_template(128) * (size / 128.0)
    raise ModelLoadError(f"unknown restoration template '{name}'")


class FaceRestorer:
    def __init__(self, session: OnnxSession, *, size: int, template: str, blend: float) -> None:
        shape = session.inputs[0].shape if session.inputs else ()
        if "input" not in session.input_names or tuple(shape[1:]) != (3, size, size):
            raise ModelLoadError(f"'{session.model_id}' does not match a {size} px restorer")
        self.session = session
        self.size = size
        self.template = restoration_template(template, size)
        self.blend = blend
        self.composer = AlphaComposer(two_band=True)

    def restore_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        x = crop_rgb.astype(np.float32) / 127.5 - 1.0
        feeds = {"input": np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)}
        (out,) = self.session.run(feeds, ["output"])
        if out.shape != (1, 3, self.size, self.size):
            raise InferenceError(f"restorer output has unexpected shape {out.shape}")
        restored = np.clip((out[0].transpose(1, 2, 0) + 1.0) * 127.5 + 0.5, 0, 255)
        return restored.astype(np.uint8)

    def apply(
        self,
        image_rgb: np.ndarray,
        face: DetectedFace,
        points106: np.ndarray,
        feather_strength: float,
        protect: Sequence[np.ndarray] = (),
        guard: bool = True,
    ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """Return (restored image, modified ROI). Pixels outside the face mask are kept."""
        aligned = align_face(image_rgb, face.landmarks, self.template, self.size)
        restored = self.restore_crop(aligned.crop)
        # restorers add detail but also shift skin tone: keep the input's low frequencies
        restored = lock_tone(restored, aligned.crop, max(1.0, TONE_LOCK_FRACTION * self.size))
        if self.blend < 1.0:
            restored = cv2.addWeighted(restored, self.blend, aligned.crop, 1.0 - self.blend, 0)
        points_crop = apply_affine(aligned.forward, points106)
        mask = landmark_mask(
            points_crop, JAW_CONTOUR_106, EYEBROWS_106, self.size, feather_strength
        )
        if guard:  # never restore (and re-texture) hair/background around the face
            mask = guard_mask(mask, aligned.crop, points_crop, feather_strength)
        out = self.composer.compose(image_rgb, restored, aligned.inverse, mask, protect=protect)
        return out, warped_roi(aligned.inverse, self.size, image_rgb.shape[:2])
