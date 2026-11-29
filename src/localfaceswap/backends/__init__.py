"""Swap backend registry.

Only backends with a verified model contract are registered. MobileFaceSwap and
GHOST (P1 candidates) are not registered until their weights, license and ONNX
contract have been verified.
"""

from __future__ import annotations

from localfaceswap.backends.base import BackendSpec, FaceSwapBackend
from localfaceswap.backends.inswapper import InSwapperBackend
from localfaceswap.exceptions import ConfigError

BACKENDS: dict[str, BackendSpec] = {
    "inswapper": BackendSpec(
        name="inswapper",
        swapper_model_id="inswapper_128",
        identity_encoder_model_id="arcface_w600k_r50",
        factory=InSwapperBackend,
    ),
}


def get_backend_spec(name: str) -> BackendSpec:
    try:
        return BACKENDS[name]
    except KeyError:
        raise ConfigError(
            f"unknown backend '{name}' (available: {', '.join(sorted(BACKENDS))})"
        ) from None


__all__ = ["BACKENDS", "BackendSpec", "FaceSwapBackend", "get_backend_spec"]
