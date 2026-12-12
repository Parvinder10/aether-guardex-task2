"""Stage 1: Image preprocessing and illumination normalisation."""

import cv2
import numpy as np

from aether.config import AetherConfig
from aether.types import PreprocessedImage


def shades_of_gray_wb(bgr: np.ndarray, p: int = 6) -> np.ndarray:
    """Apply Minkowski p-norm Shades-of-Gray colour constancy."""
    img = bgr.astype(np.float32) + 1e-6
    if p == 1:
        norm = np.mean(img, axis=(0, 1))
    else:
        norm = np.power(np.mean(np.power(img, p), axis=(0, 1)), 1.0 / p)
    mean_norm = float(np.mean(norm))
    scale = mean_norm / np.maximum(norm, 1e-6)
    # Clamp gain to avoid extreme colour distortion on monochromatic scenes
    scale = np.clip(scale, 0.65, 1.55)
    balanced = np.clip(img * scale, 0.0, 255.0).astype(np.uint8)
    return balanced


def preprocess_image(bgr_orig: np.ndarray, cfg: AetherConfig) -> PreprocessedImage:
    """Resize, normalise illumination, denoise, and compute colour/gradient maps."""
    if bgr_orig is None or bgr_orig.ndim != 3 or bgr_orig.shape[2] != 3:
        raise ValueError("Input image must be a non-empty 3-channel BGR image.")

    orig_h, orig_w = bgr_orig.shape[:2]
    long_edge = max(orig_h, orig_w)
    if long_edge > cfg.max_long_edge:
        scale = cfg.max_long_edge / float(long_edge)
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        bgr = cv2.resize(bgr_orig, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        work_w, work_h = orig_w, orig_h
        bgr = bgr_orig.copy()

    scale_x = orig_w / float(work_w)
    scale_y = orig_h / float(work_h)

    # 1. Colour constancy
    wb = shades_of_gray_wb(bgr, p=cfg.shades_of_gray_p)

    # 2. Gentle CLAHE on L* channel in Lab space
    lab_u8 = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab_u8)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid)
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge([l_eq, a_ch, b_ch])
    bgr_norm = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    # 3. Edge-preserving bilateral denoise
    bgr_clean = cv2.bilateralFilter(
        bgr_norm,
        d=cfg.bilateral_d,
        sigmaColor=cfg.bilateral_sigma_color,
        sigmaSpace=cfg.bilateral_sigma_space,
    )

    rgb = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2GRAY)

    # Convert OpenCV uint8 Lab to standard float32 Lab: L in [0,100], a,b in [-128,127]
    lab_u8_clean = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = np.empty_like(lab_u8_clean)
    lab[..., 0] = lab_u8_clean[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8_clean[..., 1] - 128.0
    lab[..., 2] = lab_u8_clean[..., 2] - 128.0

    # Scharr gradient magnitude on smoothed luminance + chroma
    gx_l = cv2.Scharr(lab[..., 0], cv2.CV_32F, 1, 0)
    gy_l = cv2.Scharr(lab[..., 0], cv2.CV_32F, 0, 1)
    gx_a = cv2.Scharr(lab[..., 1], cv2.CV_32F, 1, 0)
    gy_a = cv2.Scharr(lab[..., 1], cv2.CV_32F, 0, 1)
    gx_b = cv2.Scharr(lab[..., 2], cv2.CV_32F, 1, 0)
    gy_b = cv2.Scharr(lab[..., 2], cv2.CV_32F, 0, 1)

    grad = np.sqrt(gx_l**2 + gy_l**2 + 0.7 * (gx_a**2 + gy_a**2 + gx_b**2 + gy_b**2))
    p99 = float(np.percentile(grad, 99.0))
    grad_mag = np.clip(grad / max(p99, 1e-6), 0.0, 1.0).astype(np.float32)

    return PreprocessedImage(
        bgr=bgr_clean,
        rgb=rgb,
        lab=lab,
        hsv=hsv,
        gray=gray,
        grad_mag=grad_mag,
        scale_x=scale_x,
        scale_y=scale_y,
        orig_shape=(orig_h, orig_w),
    )
