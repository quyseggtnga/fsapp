"""BiSeNet face parsing adapter (CelebAMask-HQ, 19 classes).

Produces a soft "replaceable face" mask in aligned-crop space. Pixels classified as
inner mouth, hair, hat, ears, neck, cloth or background (hands, microphones and other
objects usually land here) are excluded, so the target keeps them.

Glasses: only the thin frames are protected. Lens areas (large blobs of the glasses
class) are replaced, so the eyes behind clear lenses come from the source identity
(keeping whole lenses lowered the identity proxy noticeably on the development set).
"""

from __future__ import annotations

import cv2
import numpy as np

from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.onnx import OnnxSession

INPUT_SIZE = 512
NUM_CLASSES = 19
LABEL_STRIDE = 2  # argmax at 256x256 (enough for a 128 px crop, ~4x cheaper than 512)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# CelebAMask-HQ ids: 1 skin, 2/3 brows, 4/5 eyes, 10 nose, 12/13 lips.
REPLACEABLE_CLASSES = (1, 2, 3, 4, 5, 10, 12, 13)
GLASSES_CLASS = 6
# Opening kernel (at 256 px) separating lens blobs from thin frames (initial value).
LENS_KERNEL = 9
EDGE_SIGMA = 1.5  # feathering at 256 px, before resizing to the crop
# Classes treated as skin by the edge guard (skin, nose, neck): hair (17), hat (18),
# ears (7/8), cloth (16) and background (0) are kept from the target around the face.
GUARD_SKIN_CLASSES = (1, 10, 14)
LIP_CLASSES = (12, 13)  # upper/lower lip (the inner mouth, 11, is not included)


def skin_map(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Soft skin/neck map (float32, ``size`` = (w, h)) from parser labels."""
    return class_map(labels, GUARD_SKIN_CLASSES, size)


def class_map(
    labels: np.ndarray, classes: tuple[int, ...], size: tuple[int, int], sigma: float = EDGE_SIGMA
) -> np.ndarray:
    """Soft map (float32, ``size`` = (w, h)) of ``classes``; ``sigma=0`` gives a binary map."""
    hit = np.isin(labels, classes).astype(np.float32)
    if sigma <= 0:
        return np.asarray(cv2.resize(hit, size, interpolation=cv2.INTER_NEAREST), np.float32)
    soft = cv2.GaussianBlur(hit, (0, 0), sigma)
    return np.clip(cv2.resize(soft, size, interpolation=cv2.INTER_AREA), 0.0, 1.0).astype(
        np.float32
    )


class FaceParser:
    def __init__(self, session: OnnxSession) -> None:
        shape = session.inputs[0].shape if session.inputs else ()
        if (
            len(session.inputs) != 1
            or len(shape) != 4
            or tuple(shape[1:])
            != (
                3,
                INPUT_SIZE,
                INPUT_SIZE,
            )
        ):
            raise ModelLoadError(f"'{session.model_id}' does not match the BiSeNet 512 contract")
        self.session = session
        self._output = [session.output_names[0]]  # main head only (aux heads are unused)
        self._lens_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LENS_KERNEL, LENS_KERNEL))

    def labels(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Class id per pixel at ``INPUT_SIZE // LABEL_STRIDE`` resolution."""
        resized = cv2.resize(crop_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        x = (resized.astype(np.float32) / 255.0 - MEAN) / STD
        blob = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
        (logits,) = self.session.run({self.session.input_names[0]: blob}, self._output)
        if logits.shape != (1, NUM_CLASSES, INPUT_SIZE, INPUT_SIZE):
            raise InferenceError(f"face parser output has unexpected shape {logits.shape}")
        return np.asarray(logits[0, :, ::LABEL_STRIDE, ::LABEL_STRIDE].argmax(axis=0))

    def replaceable_mask(
        self, crop_rgb: np.ndarray, labels: np.ndarray | None = None
    ) -> np.ndarray:
        """Soft mask (float32, crop size) of the face area the swap may replace."""
        labels = self.labels(crop_rgb) if labels is None else labels
        glasses = (labels == GLASSES_CLASS).astype(np.uint8)
        lenses = cv2.morphologyEx(glasses, cv2.MORPH_OPEN, self._lens_kernel)
        keep = (np.isin(labels, REPLACEABLE_CLASSES) | (lenses > 0)).astype(np.float32)
        soft = cv2.GaussianBlur(keep, (0, 0), EDGE_SIGMA)
        size = crop_rgb.shape[:2][::-1]
        resized_mask = cv2.resize(soft, size, interpolation=cv2.INTER_AREA)
        return np.clip(resized_mask, 0.0, 1.0).astype(np.float32)
