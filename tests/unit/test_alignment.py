import numpy as np
import pytest

from localfaceswap.analysis.alignment import (
    ARCFACE_TEMPLATE_112,
    align_face,
    apply_affine,
    arcface_template,
    estimate_similarity,
)
from localfaceswap.exceptions import FaceNotFoundError


def similarity(scale, angle_deg, tx, ty):
    a = np.deg2rad(angle_deg)
    return np.array(
        [[scale * np.cos(a), -scale * np.sin(a), tx], [scale * np.sin(a), scale * np.cos(a), ty]]
    )


def test_umeyama_recovers_known_transform():
    true = similarity(1.7, 23.0, 40.0, -12.0)
    src = ARCFACE_TEMPLATE_112.astype(np.float64)
    dst = apply_affine(true, src)
    est = estimate_similarity(src, dst)
    assert np.allclose(est, true, atol=1e-6)


def test_umeyama_rejects_degenerate():
    with pytest.raises(ValueError):
        estimate_similarity(np.ones((5, 2)), np.ones((5, 2)))


def test_templates():
    assert np.allclose(arcface_template(112), ARCFACE_TEMPLATE_112)
    t128 = arcface_template(128)
    assert np.allclose(t128[:, 0], ARCFACE_TEMPLATE_112[:, 0] + 8.0)
    assert np.allclose(t128[:, 1], ARCFACE_TEMPLATE_112[:, 1])
    with pytest.raises(ValueError):
        arcface_template(100)


def test_align_face_forward_inverse(rgb_image):
    template = arcface_template(128)
    landmarks = apply_affine(
        np.linalg.inv(np.vstack([similarity(0.5, -10, -20, -30), [0, 0, 1]]))[:2], template
    )
    aligned = align_face(rgb_image, landmarks.astype(np.float32), template, 128)
    assert aligned.crop.shape == (128, 128, 3)
    assert np.allclose(apply_affine(aligned.forward, landmarks), template, atol=1e-3)
    roundtrip = apply_affine(aligned.inverse, apply_affine(aligned.forward, landmarks))
    assert np.allclose(roundtrip, landmarks, atol=1e-6)
    assert aligned.valid_mask.shape == (128, 128)
    assert set(np.unique(aligned.valid_mask)).issubset({0.0, 1.0})


def test_align_does_not_modify_input(rgb_image):
    before = rgb_image.copy()
    align_face(
        rgb_image, (arcface_template(128) + 100).astype(np.float32), arcface_template(128), 128
    )
    assert np.array_equal(before, rgb_image)


def test_valid_mask_marks_out_of_image_region(rgb_image):
    template = arcface_template(128)
    landmarks = (template + np.array([-60.0, -60.0])).astype(np.float32)  # face near corner
    aligned = align_face(rgb_image, landmarks, template, 128)
    assert 0 < aligned.valid_mask.mean() < 1


def test_degenerate_landmarks_raise(rgb_image):
    with pytest.raises(FaceNotFoundError):
        align_face(rgb_image, np.full((5, 2), 10, np.float32), arcface_template(128), 128)


def test_downscaling_alignment_is_antialiased_and_keeps_geometry():
    import cv2

    from localfaceswap.analysis.alignment import ANTIALIAS_MIN_DOWNSCALE, affine_scale

    yy, xx = np.mgrid[0:1200, 0:1200]
    checker = (((yy // 2) + (xx // 2)) % 2 * 255).astype(np.uint8)
    image = np.repeat(checker[..., None], 3, axis=2)
    template = arcface_template(128)
    landmarks = (template * 6.0 + 200.0).astype(np.float32)  # face ~6x larger than the crop
    aligned = align_face(image, landmarks, template, 128)
    assert 1.0 / affine_scale(aligned.forward) > ANTIALIAS_MIN_DOWNSCALE
    naive = cv2.warpAffine(image, aligned.forward, (128, 128), flags=cv2.INTER_LINEAR)
    # a 2-px checkerboard averages to mid-grey; bilinear point sampling aliases it
    assert aligned.crop.std() < 0.25 * naive.std()
    assert abs(float(aligned.crop.mean()) - 127.5) < 5
    assert np.allclose(apply_affine(aligned.forward, landmarks), template, atol=1e-3)


def test_antialiased_alignment_matches_plain_warp_on_smooth_images(rgb_image):
    import cv2

    big = cv2.resize(rgb_image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    template = arcface_template(128)
    landmarks = (template * 3.0 + 300.0).astype(np.float32)
    aligned = align_face(big, landmarks, template, 128)
    plain = cv2.warpAffine(big, aligned.forward, (128, 128), flags=cv2.INTER_LINEAR)
    assert np.abs(aligned.crop.astype(int) - plain.astype(int)).mean() < 3.0


def test_crop_outside_the_image_repeats_the_border_not_black():
    """A face cut by the frame: the out-of-image crop part repeats the border pixels
    (black padding made the swap/restoration models draw dark eyes at the cut edge)."""
    from localfaceswap.analysis.alignment import align_face, arcface_template

    img = np.full((200, 200, 3), (200, 150, 120), np.uint8)
    lm = (arcface_template(112) - 56.0) * 1.2 + np.array([20.0, 100.0])  # face cut at x=0
    al = align_face(img, lm.astype(np.float32), arcface_template(128), 128)
    outside = al.valid_mask < 0.5
    assert outside.any() and (al.valid_mask > 0.5).any()
    assert np.all(np.abs(al.crop[outside].astype(int) - (200, 150, 120)).max(axis=1) <= 1)
