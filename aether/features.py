"""Stage 6: Extract HSV/Lab colour, shape, HOG and LBP features for candidates."""

import cv2
import numpy as np
from skimage.feature import local_binary_pattern

from aether.config import AetherConfig
from aether.types import CandidateRegion, FeatureVector, PreprocessedImage


def compute_global_texture_maps(prep: PreprocessedImage, cfg: AetherConfig):
    """Precompute uniform LBP maps and gradient orientations once per image."""
    lbp_small = local_binary_pattern(
        prep.gray, P=cfg.lbp_points, R=cfg.lbp_radius_small, method="uniform"
    ).astype(np.int32)
    lbp_large = local_binary_pattern(
        prep.gray, P=cfg.lbp_points, R=cfg.lbp_radius_large, method="uniform"
    ).astype(np.int32)

    gx = cv2.Sobel(prep.gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(prep.gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)

    return lbp_small, lbp_large, mag, ang


def extract_features(
    cand: CandidateRegion,
    prep: PreprocessedImage,
    cfg: AetherConfig,
    texture_maps=None,
) -> FeatureVector:
    """Extract colour, texture (LBP + HOG), and shape features for a candidate mask."""
    if texture_maps is None:
        texture_maps = compute_global_texture_maps(prep, cfg)
    lbp_small, lbp_large, grad_mag, grad_ang = texture_maps

    # Erode slightly for interior colour/texture to avoid background boundary bleed
    k3 = np.ones((3, 3), dtype=np.uint8)
    interior = cv2.erode(cand.mask.astype(np.uint8), k3) > 0
    if int(interior.sum()) < 25:
        interior = cand.mask

    # Filter out extreme specular highlights for colour estimation if enough skin pixels remain
    lab_vals = prep.lab[interior]
    chroma = np.sqrt(lab_vals[:, 1] ** 2 + lab_vals[:, 2] ** 2)
    non_spec = (lab_vals[:, 0] < 92.0) | (chroma > 10.0)
    if int(non_spec.sum()) >= 20:
        skin_lab = lab_vals[non_spec]
    else:
        skin_lab = lab_vals

    lab_median = np.median(skin_lab, axis=0).astype(np.float32)
    q75 = np.percentile(skin_lab, 75, axis=0)
    q25 = np.percentile(skin_lab, 25, axis=0)
    lab_iqr = (q75 - q25).astype(np.float32)

    # 2D Hue-Saturation histogram (OpenCV H: [0, 180), S: [0, 256))
    hs_hist = cv2.calcHist(
        [prep.hsv],
        [0, 1],
        interior.astype(np.uint8) * 255,
        [cfg.hs_bins[0], cfg.hs_bins[1]],
        [0, 180, 0, 256],
    ).ravel().astype(np.float32)
    hs_sum = float(hs_hist.sum())
    if hs_sum > 0:
        hs_hist /= hs_sum

    # Multi-scale uniform LBP histogram (P + 2 bins for uniform patterns)
    n_lbp_bins = cfg.lbp_points + 2
    h_small = np.bincount(lbp_small[interior], minlength=n_lbp_bins)[:n_lbp_bins].astype(np.float32)
    h_large = np.bincount(lbp_large[interior], minlength=n_lbp_bins)[:n_lbp_bins].astype(np.float32)
    if h_small.sum() > 0:
        h_small /= h_small.sum()
    if h_large.sum() > 0:
        h_large /= h_large.sum()
    lbp_hist = np.concatenate([h_small, h_large]).astype(np.float32)
    lbp_hist /= max(float(lbp_hist.sum()), 1e-6)

    # Orientation gradient histogram (HOG-like) inside candidate
    angs = grad_ang[interior]
    mags = grad_mag[interior]
    hog_hist, _ = np.histogram(
        angs, bins=cfg.hog_orientations, range=(0.0, 180.0), weights=mags
    )
    hog_hist = hog_hist.astype(np.float32)
    hog_sum = float(hog_hist.sum())
    if hog_sum > 0:
        hog_hist /= hog_sum

    # Shape descriptors on lightly closed mask to avoid 1-2px jagged perimeter inflation
    u8 = cv2.morphologyEx(cand.mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        c_area = float(cv2.contourArea(cnt))
        raw_perim = float(cv2.arcLength(cnt, True))
        cnt_poly = cv2.approxPolyDP(cnt, 0.012 * raw_perim, True)
        perim = float(cv2.arcLength(cnt_poly, True))
        circularity = min(1.0, (4.0 * np.pi * c_area) / max(perim * perim, 1e-6))
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = min(1.0, c_area / max(hull_area, 1e-6))
        if len(cnt) >= 5:
            (_, _), (ma, MA), _ = cv2.fitEllipse(cnt)
            a_axis = max(ma, MA) / 2.0
            b_axis = min(ma, MA) / 2.0
            eccentricity = float(np.sqrt(max(0.0, 1.0 - (b_axis / max(a_axis, 1e-6)) ** 2)))
        else:
            eccentricity = 0.0
    else:
        circularity = 0.0
        solidity = 0.0
        eccentricity = 0.0

    equiv_radius = float(np.sqrt(cand.area / np.pi))

    return FeatureVector(
        lab_median=lab_median,
        lab_iqr=lab_iqr,
        hs_hist=hs_hist,
        lbp_hist=lbp_hist,
        hog_hist=hog_hist,
        circularity=float(circularity),
        solidity=float(solidity),
        eccentricity=float(eccentricity),
        area=float(cand.area),
        equiv_radius=equiv_radius,
    )
