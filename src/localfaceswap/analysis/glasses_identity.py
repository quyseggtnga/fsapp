"""Remove the "wearing glasses" component from a source identity embedding.

InSwapper receives only the source's ArcFace embedding, so a source wearing glasses
renders faint "ghost" frames on the target. Filling the glasses in the source pixels
costs more identity than it saves (see README), but the glasses signal is largely
concentrated in a few embedding directions. ``scripts/build_glasses_basis.py`` estimates
them from synthetic glasses drawn on clean faces (basis ``B``, 4 x 512, orthonormal; clean
mean projection ``mu``). For a source detected with glasses only the excess along those
directions is removed:

    e' = normalize(e - (strength * max(B e - mu, 0)) @ B)

A face whose projections are at or below the clean mean is unchanged. The basis is tied
to the identity encoder it was built with (contract ``encoder`` in the manifest).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from localfaceswap.exceptions import ModelLoadError

EMBEDDING_DIM = 512
ORTHONORMAL_TOL = 1e-3


class GlassesIdentityCorrector:
    def __init__(self, path: Path, *, model_id: str, encoder_id: str, contract: dict[str, Any]):
        expected = contract.get("encoder")
        if expected != encoder_id:
            raise ModelLoadError(
                f"'{model_id}' was built for encoder '{expected}', not '{encoder_id}'"
            )
        try:
            with np.load(path, allow_pickle=False) as data:  # no pickle: arrays only
                basis = np.asarray(data["basis"], dtype=np.float32)
                mu = np.asarray(data["mu"], dtype=np.float32)
        except (OSError, KeyError, ValueError) as exc:
            raise ModelLoadError(f"cannot read '{model_id}': {exc}") from exc
        rows = int(contract.get("directions", -1))
        if basis.shape != (rows, EMBEDDING_DIM) or mu.shape != (rows,):
            raise ModelLoadError(
                f"'{model_id}' has shapes {basis.shape}/{mu.shape}, "
                f"expected ({rows}, {EMBEDDING_DIM})/({rows},)"
            )
        if not (np.isfinite(basis).all() and np.isfinite(mu).all()):
            raise ModelLoadError(f"'{model_id}' contains non-finite values")
        if np.abs(basis @ basis.T - np.eye(rows)).max() > ORTHONORMAL_TOL:
            raise ModelLoadError(f"'{model_id}' basis is not orthonormal")
        self.model_id = model_id
        self.basis = basis
        self.mu = mu

    def correct(self, embedding: np.ndarray, strength: float) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the corrected (L2-normalised) embedding and summary metadata."""
        e = np.asarray(embedding, dtype=np.float32)
        excess = np.maximum(self.basis @ e - self.mu, 0.0) * float(strength)
        corrected = e - excess @ self.basis
        norm = float(np.linalg.norm(corrected))
        if not np.isfinite(norm) or norm < 1e-6:
            return e, {"applied": False, "strength": strength}
        corrected = (corrected / norm).astype(np.float32)
        info = {
            "applied": bool(excess.any()),
            "strength": strength,
            # similarity of the corrected to the original embedding (how much was removed)
            "identity_cos": round(float(corrected @ e / max(float(np.linalg.norm(e)), 1e-6)), 4),
        }
        return corrected, info
