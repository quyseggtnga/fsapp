import numpy as np
import pytest

from localfaceswap.exceptions import ConfigError
from localfaceswap.processing.colors import MAX_MEAN_SHIFT, match_color_lab
from localfaceswap.processing.masks import generate_mask


@pytest.mark.parametrize("mode", ["soft", "ellipse"])
@pytest.mark.parametrize("feather", [0.05, 0.12, 0.3])
def test_mask_bounds_and_border(mode, feather):
    mask = generate_mask(mode, 128, feather)
    assert mask.dtype == np.float32 and mask.shape == (128, 128)
    assert mask.min() >= 0.0 and mask.max() <= 1.0
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    assert np.all(border == 0.0)
    assert mask[64, 64] > 0.99


def test_mask_invalid():
    with pytest.raises(ConfigError):
        generate_mask("hexagon", 128, 0.1)
    with pytest.raises(ConfigError):
        generate_mask("soft", 128, 0.5)


def test_color_match_identity_when_same(rgb_image):
    crop = rgb_image[:128, :128]
    mask = np.ones((128, 128), np.float32)
    out, _ = match_color_lab(crop, crop, mask)
    assert np.abs(out.astype(int) - crop.astype(int)).max() <= 2


def test_color_match_moves_toward_reference_and_is_bounded(rgb_image):
    crop = rgb_image[:128, :128]
    darker = (crop.astype(np.float32) * 0.5).astype(np.uint8)
    mask = np.ones((128, 128), np.float32)
    out, params = match_color_lab(darker, crop, mask)
    assert out.mean() > darker.mean()
    assert all(
        abs(s) <= m + 1e-6 for s, m in zip(params["mean_shift"], MAX_MEAN_SHIFT, strict=True)
    )
    assert out.dtype == np.uint8 and np.isfinite(out).all()


def test_color_match_small_region_is_noop(rgb_image):
    crop = rgb_image[:128, :128]
    out, _ = match_color_lab(crop, 255 - crop, np.zeros((128, 128), np.float32))
    assert np.array_equal(out, crop) and out is not crop
