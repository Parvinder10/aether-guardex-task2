"""Unit tests for Stage 1 preprocessing and illumination normalisation."""

import numpy as np

from aether.config import AetherConfig
from aether.preprocess import preprocess_image
from tests.synthetic import generate_fruit_scene


def test_preprocess_warm_cast_normalisation():
    cfg = AetherConfig()
    neutral_img, _, _ = generate_fruit_scene(warm_lighting=False, seed=10)
    warm_img, _, _ = generate_fruit_scene(warm_lighting=True, seed=10)

    p_neutral = preprocess_image(neutral_img, cfg)
    p_warm = preprocess_image(warm_img, cfg)

    # Mean background b* shift should be substantially reduced by Shades-of-Gray WB
    raw_b_diff = abs(float(warm_img[..., 2].mean() - warm_img[..., 0].mean()))
    norm_b_diff = abs(float(p_warm.bgr[..., 2].mean() - p_warm.bgr[..., 0].mean()))
    assert norm_b_diff < raw_b_diff

    assert p_neutral.lab.shape[:2] == p_neutral.gray.shape
    assert p_neutral.grad_mag.min() >= 0.0 and p_neutral.grad_mag.max() <= 1.0


def test_preprocess_resize_preserves_scale():
    cfg = AetherConfig(max_long_edge=480)
    big = np.full((960, 1280, 3), 128, dtype=np.uint8)
    prep = preprocess_image(big, cfg)

    assert max(prep.gray.shape) == 480
    assert abs(prep.scale_x - (1280.0 / 480.0)) < 0.05
    assert abs(prep.scale_y - (960.0 / 360.0)) < 0.05
