"""ONNX Runtime session factory.

Sessions are created once per model and reused for every call (no per-image loads).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from localfaceswap.exceptions import InferenceError, ModelLoadError
from localfaceswap.runtime.providers import verify_session_providers

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[Any, ...]
    dtype: str


class OnnxSession:
    """Thin wrapper over ``onnxruntime.InferenceSession`` with contract checks."""

    def __init__(
        self,
        model_path: Path,
        *,
        model_id: str,
        providers: list[str],
        threads: int = 0,
        strict_provider: bool = True,
    ) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3  # errors only; avoid noisy initializer warnings
        if threads > 0:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        try:
            self._session: Any = ort.InferenceSession(
                str(model_path), sess_options=options, providers=providers
            )
        except Exception as exc:  # onnxruntime raises several unrelated types
            raise ModelLoadError(f"failed to create session for '{model_id}': {exc}") from exc
        self.model_id = model_id
        self.requested_providers = list(providers)
        self.providers = list(self._session.get_providers())
        verify_session_providers(
            self.requested_providers, self.providers, strict=strict_provider, model_id=model_id
        )
        self.inputs = [
            TensorSpec(i.name, tuple(i.shape), i.type) for i in self._session.get_inputs()
        ]
        self.outputs = [
            TensorSpec(o.name, tuple(o.shape), o.type) for o in self._session.get_outputs()
        ]

    @property
    def input_names(self) -> list[str]:
        return [spec.name for spec in self.inputs]

    @property
    def output_names(self) -> list[str]:
        return [spec.name for spec in self.outputs]

    def run(
        self, feeds: dict[str, np.ndarray], output_names: list[str] | None = None
    ) -> list[np.ndarray]:
        """Run the session; ``output_names`` limits fetched outputs (default: all)."""
        for name, value in feeds.items():
            if value.dtype != np.float32:
                raise InferenceError(f"'{self.model_id}': input '{name}' must be float32")
            if not np.all(np.isfinite(value)):
                raise InferenceError(f"'{self.model_id}': input '{name}' contains NaN/Inf")
        try:
            outputs = self._session.run(output_names, feeds)
        except Exception as exc:
            raise InferenceError(f"inference failed for '{self.model_id}': {exc}") from exc
        result = [np.asarray(o) for o in outputs]
        names = output_names if output_names is not None else self.output_names
        for name, value in zip(names, result, strict=False):
            if not np.all(np.isfinite(value)):
                raise InferenceError(f"'{self.model_id}': output '{name}' contains NaN/Inf")
        return result

    def close(self) -> None:
        self._session = None
