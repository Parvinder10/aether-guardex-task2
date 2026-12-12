"""Stage 3: Candidate object generation using colour, edges, contours and morphology."""

from typing import List
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from aether.config import AetherConfig
from aether.types import CandidateRegion, PreprocessedImage, SuperpixelGraph


def _normalise_map(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    hi = float(np.percentile(arr, pct))
    if hi <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / hi, 0.0, 1.0).astype(np.float32)


def generate_candidates(
    prep: PreprocessedImage,
    sp_graph: SuperpixelGraph,
    cfg: AetherConfig,
) -> List[CandidateRegion]:
    """Generate foreground candidate regions across the entire image."""
    h, w = prep.gray.shape
    img_area = float(h * w)

    # 1. Chroma & saturation maps (shadows and neutral surfaces have low values)
    chroma = np.sqrt(prep.lab[..., 1] ** 2 + prep.lab[..., 2] ** 2)
    chroma_norm = _normalise_map(chroma, 98.0)
    sat_norm = prep.hsv[..., 1].astype(np.float32) / 255.0

    # 2. Background colour distance estimated from image border superpixels
    border_mask = np.zeros((h, w), dtype=bool)
    margin = max(4, int(0.04 * min(h, w)))
    border_mask[:margin, :] = True
    border_mask[-margin:, :] = True
    border_mask[:, :margin] = True
    border_mask[:, -margin:] = True

    border_sp = np.unique(sp_graph.labels[border_mask])
    if len(border_sp) > 0:
        bg_lab = np.median(sp_graph.sp_lab[border_sp], axis=0)
        bg_dist = np.linalg.norm(prep.lab - bg_lab[None, None, :], axis=2)
        bg_dist_norm = _normalise_map(bg_dist, 98.0)
    else:
        bg_dist_norm = chroma_norm

    # 3. Smoothed edge energy
    edge_blur = cv2.GaussianBlur(prep.grad_mag, (0, 0), sigmaX=3.0)
    edge_norm = _normalise_map(edge_blur, 98.0)

    fg_prob = (
        cfg.fg_chroma_weight * chroma_norm
        + cfg.fg_sat_weight * sat_norm
        + 0.25 * bg_dist_norm
        + cfg.fg_edge_weight * edge_norm
    )
    fg_prob = np.clip(fg_prob, 0.0, 1.0)

    # 4. Superpixel-level pooling for region consistency
    flat_labels = sp_graph.labels.ravel()
    sp_fg = np.bincount(flat_labels, weights=fg_prob.ravel(), minlength=sp_graph.n_segments) / np.maximum(
        sp_graph.sp_areas, 1
    )

    sp_fg_u8 = np.clip(sp_fg * 255.0, 0, 255).astype(np.uint8)
    otsu_sp, _ = cv2.threshold(sp_fg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sp_thresh = max(cfg.fg_sp_fill_threshold * 0.7, float(otsu_sp) / 255.0)
    sp_mask = (sp_fg >= sp_thresh)[sp_graph.labels]

    # 5. Pixel-level adaptive threshold intersected/combined with superpixel mask
    fg_u8 = np.clip(fg_prob * 255.0, 0, 255).astype(np.uint8)
    otsu_px, _ = cv2.threshold(fg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    px_thresh = max(0.22, float(otsu_px) / 255.0 * 0.92)
    px_mask = fg_prob >= px_thresh

    combined = (sp_mask & px_mask) | (fg_prob >= min(0.95, px_thresh + 0.12))

    # 6. Morphology: close gaps, fill specular highlight holes, open small noise
    k_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.morph_close_kernel, cfg.morph_close_kernel)
    )
    k_open = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (cfg.morph_open_kernel, cfg.morph_open_kernel)
    )
    mask_u8 = combined.astype(np.uint8) * 255
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)
    mask_bool = binary_fill_holes(mask_u8 > 0)
    mask_u8 = cv2.morphologyEx(mask_bool.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_open)
    mask_bool = binary_fill_holes(mask_u8 > 0)

    # 7. Connected components into CandidateRegions
    num_labels, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )

    min_area = max(120, int(cfg.min_fruit_area_ratio * img_area))
    max_area = int(cfg.max_fruit_area_ratio * img_area)

    candidates: List[CandidateRegion] = []
    cid = 0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        comp_mask = cc_labels == idx
        mean_fg = float(np.mean(fg_prob[comp_mask]))
        candidates.append(
            CandidateRegion(
                cid=cid,
                mask=comp_mask,
                bbox=(x, y, x + bw, y + bh),
                area=area,
                centroid=(float(centroids[idx, 0]), float(centroids[idx, 1])),
                source="blob",
                fg_score=mean_fg,
            )
        )
        cid += 1

    return candidates
