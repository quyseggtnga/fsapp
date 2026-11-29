"""Execution provider selection and verification."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from localfaceswap.exceptions import ConfigError, UnsupportedProviderError

logger = logging.getLogger(__name__)

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"


def available_providers() -> list[str]:
    """Providers reported by the installed ONNX Runtime build."""
    import onnxruntime as ort

    return list(ort.get_available_providers())


def select_providers(
    device: str,
    *,
    strict: bool = True,
    available: Sequence[str] | None = None,
) -> list[str]:
    """Return the ordered provider list for ``device``.

    With ``strict=True`` a CUDA request never silently degrades to CPU.
    """
    if device == "cpu":
        return [CPU_PROVIDER]
    if device == "cuda":
        avail = list(available) if available is not None else available_providers()
        if CUDA_PROVIDER not in avail:
            if strict:
                raise UnsupportedProviderError(
                    "CUDA was requested but CUDAExecutionProvider is not available in this "
                    "ONNX Runtime build (install the 'cuda' extra in a separate environment)."
                )
            logger.warning("CUDAExecutionProvider unavailable; falling back to CPU (non-strict)")
            return [CPU_PROVIDER]
        return [CUDA_PROVIDER, CPU_PROVIDER]
    raise ConfigError(f"unsupported device '{device}' (expected 'cpu' or 'cuda')")


def verify_session_providers(
    requested: Sequence[str], actual: Sequence[str], *, strict: bool, model_id: str
) -> None:
    """Check that the session actually uses the primary requested provider."""
    primary = requested[0]
    if primary not in actual:
        message = (
            f"model '{model_id}': requested provider {primary} but session uses {list(actual)}"
        )
        if strict:
            raise UnsupportedProviderError(message)
        logger.warning("%s (non-strict, continuing)", message)
