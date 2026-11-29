"""Shared data types.

Public image convention: ``RGB``, ``uint8``, ``H x W x 3``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ImageData:
    """A validated, orientation-normalized RGB uint8 image."""

    rgb: np.ndarray
    source_format: str | None = None
    had_alpha: bool = False
    exif_transposed: bool = False

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


@dataclass
class DetectedFace:
    """A detected face in original image coordinates.

    ``bbox`` is ``(x1, y1, x2, y2)`` in pixels, ``landmarks`` is a ``(5, 2)`` float32
    array ordered: left eye, right eye, nose, left mouth corner, right mouth corner
    (image-left / image-right).
    """

    bbox: tuple[int, int, int, int]
    landmarks: np.ndarray
    confidence: float
    identity_embedding: np.ndarray | None = None
    pose: tuple[float, float, float] | None = None

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)


@dataclass(frozen=True)
class AlignedFace:
    """An aligned face crop with its forward/inverse affine transforms."""

    crop: np.ndarray  # RGB uint8, crop_size x crop_size x 3
    forward: np.ndarray  # 2x3, image -> crop
    inverse: np.ndarray  # 2x3, crop -> image
    crop_size: int
    image_size: tuple[int, int]  # (height, width) of the original image
    valid_mask: np.ndarray  # float32 crop_size x crop_size, 1 where crop samples the image


@dataclass
class SwapResult:
    """Result of a single swap."""

    image: np.ndarray
    output_path: str | None
    processing_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)
