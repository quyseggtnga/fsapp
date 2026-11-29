import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from localfaceswap.exceptions import InvalidImageError, OutputWriteError
from localfaceswap.io.images import (
    decode_image_bytes,
    load_image,
    validate_rgb_array,
    write_image_atomic,
)
from localfaceswap.io.metadata import read_provenance

LIMITS = {"max_file_bytes": 10_000_000, "max_pixels": 10_000_000}


def save(img: Image.Image, path: Path, fmt: str, **kw) -> Path:
    img.save(path, format=fmt, **kw)
    return path


def test_load_png_and_jpeg(tmp_path, rgb_image):
    img = Image.fromarray(rgb_image)
    for fmt, ext in (("PNG", "png"), ("JPEG", "jpg")):
        data = load_image(save(img, tmp_path / f"a.{ext}", fmt), **LIMITS)
        assert data.rgb.shape == rgb_image.shape and data.rgb.dtype == np.uint8
        assert data.source_format == fmt


def test_alpha_is_dropped_and_flagged(tmp_path):
    rgba = Image.new("RGBA", (20, 10), (10, 20, 30, 128))
    data = load_image(save(rgba, tmp_path / "a.png", "PNG"), **LIMITS)
    assert data.had_alpha and data.rgb.shape == (10, 20, 3)
    assert tuple(data.rgb[0, 0]) == (10, 20, 30)


def test_exif_orientation_applied(tmp_path):
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    data = load_image(save(img, tmp_path / "o.jpg", "JPEG", exif=exif.tobytes()), **LIMITS)
    assert data.exif_transposed and data.rgb.shape[:2] == (40, 20)


def test_format_detected_by_content_not_extension(tmp_path, rgb_image):
    path = save(Image.fromarray(rgb_image), tmp_path / "really_png.jpg", "PNG")
    assert load_image(path, **LIMITS).source_format == "PNG"


@pytest.mark.parametrize(
    "payload",
    [b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + b"garbage" * 20, b"GIF89a" + b"\x00" * 20],
)
def test_corrupt_or_unsupported_bytes(payload):
    with pytest.raises(InvalidImageError):
        decode_image_bytes(payload, max_pixels=1_000_000)


def test_pixel_limit_checked_before_decode(tmp_path):
    big = Image.new("RGB", (200, 200))
    path = save(big, tmp_path / "big.png", "PNG")
    with pytest.raises(InvalidImageError, match="pixels"):
        load_image(path, max_file_bytes=10_000_000, max_pixels=1000)


def test_file_size_limit_and_missing(tmp_path, rgb_image):
    path = save(Image.fromarray(rgb_image), tmp_path / "a.png", "PNG")
    with pytest.raises(InvalidImageError, match="bytes"):
        load_image(path, max_file_bytes=10, max_pixels=10_000_000)
    with pytest.raises(InvalidImageError, match="not found"):
        load_image(tmp_path / "missing.png", **LIMITS)


def test_error_messages_do_not_leak_paths(tmp_path):
    secret = tmp_path / "private_name_123.png"
    with pytest.raises(InvalidImageError) as info:
        load_image(secret, **LIMITS)
    assert "private_name_123" not in str(info.value)


@pytest.mark.parametrize(
    "array",
    [
        np.zeros((4, 4, 3), np.float32),
        np.zeros((4, 4), np.uint8),
        np.zeros((4, 4, 4), np.uint8),
        np.zeros((0, 4, 3), np.uint8),
        [[1, 2, 3]],
    ],
)
def test_validate_rgb_array_rejects(array):
    with pytest.raises(InvalidImageError):
        validate_rgb_array(array)


def test_atomic_write_png_with_provenance(tmp_path, rgb_image):
    out = write_image_atomic(rgb_image, tmp_path / "sub" / "out.png", overwrite=False)
    with Image.open(out) as img:
        assert np.array_equal(np.asarray(img.convert("RGB")), rgb_image)
        assert "edited" in read_provenance(img)["Description"]
    assert [p.name for p in out.parent.iterdir()] == ["out.png"]


def test_jpeg_provenance(tmp_path, rgb_image):
    out = write_image_atomic(rgb_image, tmp_path / "out.jpg", overwrite=False)
    with Image.open(out) as img:
        assert "edited" in read_provenance(img)["Description"]


def test_no_overwrite_and_bad_extension(tmp_path, rgb_image):
    out = write_image_atomic(rgb_image, tmp_path / "out.png", overwrite=False)
    before = out.read_bytes()
    with pytest.raises(OutputWriteError, match="exists"):
        write_image_atomic(rgb_image, out, overwrite=False)
    assert out.read_bytes() == before
    with pytest.raises(OutputWriteError, match="extension"):
        write_image_atomic(rgb_image, tmp_path / "out.gif", overwrite=True)


def test_failed_encode_leaves_no_partial_file(tmp_path):
    with pytest.raises(InvalidImageError):
        write_image_atomic(np.zeros((4, 4), np.uint8), tmp_path / "x.png", overwrite=True)
    assert list(tmp_path.iterdir()) == []


def test_roundtrip_bytes_decode(rgb_image):
    buf = io.BytesIO()
    Image.fromarray(rgb_image).save(buf, format="PNG")
    assert np.array_equal(decode_image_bytes(buf.getvalue(), max_pixels=10**7).rgb, rgb_image)
