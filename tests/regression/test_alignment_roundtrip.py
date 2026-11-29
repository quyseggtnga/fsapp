"""Regression: align -> inverse warp (unmodified crop) -> blend must reproduce the target.

If this round-trip fails, debug alignment/inverse warp before the swap model.
"""

import numpy as np
import pytest

from localfaceswap.analysis.alignment import align_face, arcface_template
from localfaceswap.processing.blending import AlphaComposer, warped_roi
from localfaceswap.processing.masks import generate_mask
from localfaceswap.processing.quality import validate_output
from tests.conftest import face_at, synthetic_image


@pytest.mark.parametrize(("cx", "cy", "scale"), [(320, 240, 1.0), (300, 200, 2.5), (100, 380, 0.6)])
@pytest.mark.parametrize("mode", ["soft", "ellipse"])
def test_roundtrip_reproduces_target(cx, cy, scale, mode):
    target = synthetic_image(480, 640, seed=7)
    face = face_at(cx, cy, scale)
    aligned = align_face(target, face.landmarks, arcface_template(128), 128)
    mask = generate_mask(mode, 128, 0.12)
    result = AlphaComposer().compose(target, aligned.crop, aligned.inverse, mask)
    roi = warped_roi(aligned.inverse, 128, target.shape[:2])
    x0, y0, x1, y1 = roi
    diff = np.abs(result.astype(int) - target.astype(int))
    assert diff[y0:y1, x0:x1].mean() < 2.0  # interpolation error only
    outside = np.ones(target.shape[:2], bool)
    outside[y0:y1, x0:x1] = False
    assert diff[outside].max() == 0


def test_zero_mask_changes_nothing():
    target = synthetic_image(seed=3)
    aligned = align_face(target, face_at(320, 240, 1.0).landmarks, arcface_template(128), 128)
    result = AlphaComposer().compose(
        target, 255 - aligned.crop, aligned.inverse, np.zeros((128, 128), np.float32)
    )
    assert np.array_equal(result, target)


def test_validate_output_detects_background_change():
    from localfaceswap.exceptions import QualityCheckError

    target = synthetic_image(seed=4)
    result = target.copy()
    result[100:120, 100:120] = 0
    validate_output(result, target, (90, 90, 130, 130))
    result[0, 0] = 255 - result[0, 0]
    with pytest.raises(QualityCheckError, match="outside"):
        validate_output(result, target, (90, 90, 130, 130))
    with pytest.raises(QualityCheckError, match="unchanged"):
        validate_output(target.copy(), target, (90, 90, 130, 130))
