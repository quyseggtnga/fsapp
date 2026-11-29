"""Image loading, validation and atomic output writing.

Public convention: RGB, uint8, H x W x 3. Formats are detected from file *content*
(magic bytes), not extensions. Pixel limits are enforced before full decoding to
guard against decompression bombs.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from localfaceswap.exceptions import InvalidImageError, OutputWriteError
from localfaceswap.io.metadata import provenance_save_kwargs
from localfaceswap.types import ImageData

SUPPORTED_INPUT_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
OUTPUT_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}


def sniff_format(data: bytes) -> str | None:
    """Detect the image format from magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    if data.startswith(b"BM"):
        return "BMP"
    return None


def decode_image_bytes(data: bytes, *, max_pixels: int, role: str = "image") -> ImageData:
    """Decode bytes into a validated RGB uint8 ``ImageData``."""
    if not data:
        raise InvalidImageError(f"{role} image is empty")
    fmt = sniff_format(data)
    if fmt is None:
        raise InvalidImageError(f"{role} image has an unsupported or unrecognized format")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                if img.format not in SUPPORTED_INPUT_FORMATS or img.format != fmt:
                    raise InvalidImageError(
                        f"{role} image content does not match a supported format"
                    )
                width, height = img.size
                if width <= 0 or height <= 0:
                    raise InvalidImageError(f"{role} image has invalid dimensions")
                if width * height > max_pixels:
                    raise InvalidImageError(
                        f"{role} image has {width * height} pixels, above the limit {max_pixels}"
                    )
                img.load()
                transposed = ImageOps.exif_transpose(img)
                exif_applied = transposed is not img
                had_alpha = img.mode in {"RGBA", "LA", "PA", "RGBa", "La"} or (
                    "transparency" in img.info
                )
                rgb_img = transposed.convert("RGB")
                rgb = np.array(rgb_img, dtype=np.uint8)
    except InvalidImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImageError(f"{role} image rejected as a decompression bomb") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError(f"{role} image is corrupt or unreadable") from exc
    validate_rgb_array(rgb, role=role, max_pixels=max_pixels)
    return ImageData(rgb=rgb, source_format=fmt, had_alpha=had_alpha, exif_transposed=exif_applied)


def load_image(
    path: str | os.PathLike[str], *, max_file_bytes: int, max_pixels: int, role: str = "image"
) -> ImageData:
    """Read and validate an image file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise InvalidImageError(f"{role} image file not found")
    size = file_path.stat().st_size
    if size > max_file_bytes:
        raise InvalidImageError(f"{role} image is {size} bytes, above the limit {max_file_bytes}")
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise InvalidImageError(f"{role} image could not be read") from exc
    return decode_image_bytes(data, max_pixels=max_pixels, role=role)


def validate_rgb_array(
    array: object, *, role: str = "image", max_pixels: int | None = None
) -> np.ndarray:
    """Validate a public RGB uint8 HxWx3 array. Returns it (C-contiguous, not modified)."""
    if not isinstance(array, np.ndarray):
        raise InvalidImageError(f"{role} must be a numpy.ndarray")
    if array.dtype != np.uint8:
        raise InvalidImageError(f"{role} must have dtype uint8, got {array.dtype}")
    if array.ndim != 3 or array.shape[2] != 3:
        raise InvalidImageError(f"{role} must have shape HxWx3, got {array.shape}")
    height, width = int(array.shape[0]), int(array.shape[1])
    if height < 1 or width < 1:
        raise InvalidImageError(f"{role} has empty dimensions")
    if max_pixels is not None and height * width > max_pixels:
        raise InvalidImageError(f"{role} has {height * width} pixels, above the limit {max_pixels}")
    return np.ascontiguousarray(array)


def output_format_for(path: Path) -> str:
    fmt = OUTPUT_FORMATS.get(path.suffix.lower())
    if fmt is None:
        raise OutputWriteError(
            f"unsupported output extension '{path.suffix}' (use one of {sorted(OUTPUT_FORMATS)})"
        )
    return fmt


def prepare_output_path(path: str | os.PathLike[str], *, overwrite: bool) -> Path:
    """Validate the output path *before* inference: extension, overwrite, writability."""
    out = Path(path)
    output_format_for(out)
    if out.exists() and not overwrite:
        raise OutputWriteError("output file already exists (use overwrite to replace it)")
    if out.exists() and not out.is_file():
        raise OutputWriteError("output path exists and is not a file")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".lfs-probe-"):
            pass
    except OSError as exc:
        raise OutputWriteError("output directory is not writable") from exc
    return out


def encode_image(rgb: np.ndarray, fmt: str, *, provenance: bool) -> bytes:
    """Encode an RGB uint8 array to PNG/JPEG bytes."""
    validate_rgb_array(rgb, role="output")
    buffer = io.BytesIO()
    try:
        image = Image.fromarray(rgb, mode="RGB")
        kwargs = provenance_save_kwargs(fmt) if provenance else {}
        if fmt == "JPEG":
            kwargs.setdefault("quality", 95)
        if fmt == "PNG":
            # Measured on a 1024x1024 output: level 3 ~67 ms vs default 6 ~103 ms, +4% size.
            kwargs.setdefault("compress_level", 3)
        image.save(buffer, format=fmt, **kwargs)
    except (OSError, ValueError) as exc:
        raise OutputWriteError(f"failed to encode output as {fmt}") from exc
    return buffer.getvalue()


def write_image_atomic(
    rgb: np.ndarray, path: str | os.PathLike[str], *, overwrite: bool, provenance: bool = True
) -> Path:
    """Encode then write via temp file + atomic rename (no partial outputs)."""
    out = prepare_output_path(path, overwrite=overwrite)
    payload = encode_image(rgb, output_format_for(out), provenance=provenance)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=".lfs-tmp-", suffix=out.suffix, delete=False
        ) as handle:
            tmp_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, out)
        tmp_name = None
    except OSError as exc:
        raise OutputWriteError("failed to write output file") from exc
    finally:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
    return out
