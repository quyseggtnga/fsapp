"""Swap one source identity onto many targets (identity encoded once, sessions reused).

Usage: python examples/batch_swap.py SOURCE OUTPUT_DIR TARGET [TARGET ...]
"""

from __future__ import annotations

import sys

from localfaceswap import FaceSwapError, FaceSwapper, load_config


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    source, output_dir, *targets = sys.argv[1:]
    failures = 0
    with FaceSwapper(load_config()) as swapper:
        identity = swapper.extract_identity(source)  # cached for every target
        print(f"source face index {identity.face_index} of {identity.num_faces}")
        for target in targets:
            try:
                # swap_batch re-encodes nothing per target; one call per target lets us
                # continue after a failure on a single image.
                (result,) = swapper.swap_batch(source, [target], output_dir, overwrite=True)
                print(f"ok   {result.output_path} ({result.processing_time_ms:.0f} ms)")
            except FaceSwapError as exc:
                failures += 1
                print(f"fail {target}: [{exc.code}] {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
