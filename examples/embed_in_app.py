"""Embedding the engine in another application (NumPy in, NumPy out).

Create one FaceSwapper per process/worker and reuse it; never create inference
sessions per request. Arrays are RGB uint8 HxWx3 and are not modified in place.
"""

from __future__ import annotations

import numpy as np

from localfaceswap import FaceSwapError, FaceSwapper, SwapConfig


class SwapService:
    """Minimal host-application wrapper with explicit lifecycle."""

    def __init__(self, config: SwapConfig | None = None) -> None:
        self._swapper = FaceSwapper(config or SwapConfig(device="cpu"))

    def swap(self, source_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
        return self._swapper.swap_array(source_rgb=source_rgb, target_rgb=target_rgb).image

    def close(self) -> None:
        self._swapper.close()


if __name__ == "__main__":
    import sys

    from PIL import Image

    if len(sys.argv) != 4:
        print("Usage: python examples/embed_in_app.py SOURCE TARGET OUTPUT")
        raise SystemExit(2)
    service = SwapService()
    try:
        src = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
        tgt = np.asarray(Image.open(sys.argv[2]).convert("RGB"))
        Image.fromarray(service.swap(src, tgt)).save(sys.argv[3])
    except FaceSwapError as exc:
        print(f"error [{exc.code}]: {exc}")
        raise SystemExit(exc.exit_code) from None
    finally:
        service.close()
