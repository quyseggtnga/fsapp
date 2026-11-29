"""localfaceswap — local, offline-first face swap engine (research prototype).

Importing this package never downloads models or creates inference sessions.
"""

from __future__ import annotations

import logging

from localfaceswap._version import __version__
from localfaceswap.api import FaceSwapper, inspect_image, swap_array, swap_image
from localfaceswap.config import SwapConfig, load_config
from localfaceswap.exceptions import FaceSwapError
from localfaceswap.types import SwapResult

logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "FaceSwapError",
    "FaceSwapper",
    "SwapConfig",
    "SwapResult",
    "__version__",
    "inspect_image",
    "load_config",
    "swap_array",
    "swap_image",
]
