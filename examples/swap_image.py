"""Swap one image pair with the public API.

Usage: python examples/swap_image.py SOURCE TARGET OUTPUT
Only use images you have the right and consent to process.
"""

from __future__ import annotations

import sys

from localfaceswap import FaceSwapError, FaceSwapper, SwapConfig


def main() -> int:
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    source, target, output = sys.argv[1:]
    config = SwapConfig(backend="inswapper", device="cpu", enhancement=False)
    try:
        with FaceSwapper(config) as swapper:
            result = swapper.swap_image(source=source, target=target, output=output)
    except FaceSwapError as exc:
        print(f"error [{exc.code}]: {exc}")
        return exc.exit_code
    print(result.output_path)
    print(f"{result.processing_time_ms:.1f} ms", result.metadata["timings_ms"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
