"""Swap backend contract.

Each backend declares its own crop size, alignment template, required identity
encoder and identity transform. Nothing is assumed to be shared between models.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class FaceSwapBackend(Protocol):
    name: str
    model_id: str
    crop_size: int
    required_identity_encoder: str

    def load(self) -> None: ...

    def alignment_template(self) -> np.ndarray: ...

    def prepare_identity(self, embedding: np.ndarray) -> np.ndarray:
        """Convert an encoder embedding into the backend's identity tensor."""
        ...

    def swap(self, source_identity: np.ndarray, target_face: np.ndarray) -> np.ndarray:
        """Swap an aligned RGB uint8 target crop; returns an RGB uint8 crop of equal size."""
        ...

    @property
    def providers(self) -> list[str]: ...

    def close(self) -> None: ...


BackendFactory = Callable[..., FaceSwapBackend]


@dataclass(frozen=True)
class BackendSpec:
    """Registry entry binding a backend name to its model IDs and factory."""

    name: str
    swapper_model_id: str
    identity_encoder_model_id: str
    factory: Callable[[Path, str, list[str], int, bool], FaceSwapBackend]
