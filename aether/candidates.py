"""Stage 3: Candidate object generation using colour, edges, contours, morphology, and optional exemplar saliency."""

from typing import Dict, List, Optional
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from aether.config import AetherConfig
from aether.types import CandidateRegion, ExemplarPrototype, PreprocessedImage, SuperpixelGraph


def _normalise_map(arr: np.ndarray, pct: float = 98.0) -> np.ndarray:
    hi = float(np.percentile(arr, pct))
    if hi <= 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip(arr / hi, 0.0, 1.0).astype(np.float32)


def _exemplar_saliency_map(
    prep: PreprocessedImage,
    prototypes: Dict[str, ExemplarPrototype],
) -> np.ndarray:
    """Compute per-pixel Lab similarity to the nearest user-selected exemplar sample."""
    best_sim = np.zeros(prep.gray.shape, dtype=np.float32)
    for proto in prototypes.values():
        for sample in proto.samples:
            dl = 0.30 * (prep.lab[..., 0] - sample.lab_median[0])
            da = prep.lab[..., 1] - sample.lab_median[1]
            db = prep.lab[..., 2] - sample.lab_median[2]
            dist = np.sqrt(dl * dl + da * da + db * db)
            sim = np.exp(-dist / 22.0).astype(np.float32)
            best_sim = np.maximum(best_sim, sim)
    return best_sim


def generate_candidates(
    prep: PreprocessedImage,
    sp_graph: SuperpixelGraph,
    cfg: AetherConfig,
    prototypes: Optional[Dict[str, ExemplarPrototype]] = None,
) -> List[CandidateRegion]:
    """Generate foreground candidate regions across the entire image."""
    h, w = prep.gray.shape
    img_area = float(h * w)

    # 1. Unsupervised chroma & saturation maps (shadows and neutral surfaces have low values)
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

    fg_unsup = (
        cfg.fg_chroma_weight * chroma_norm
        + cfg.fg_sat_weight * sat_norm
        + 0.25 * bg_dist_norm
        + cfg.fg_edge_weight * edge_norm
    )
    fg_unsup = np.clip(fg_unsup, 0.0, 1.0)

    if prototypes:
        ex_sim = _exemplar_saliency_map(prep, prototypes)
        # Blend exemplar similarity with unsupervised foreground saliency
        fg_prob = np.maximum(0.45 * fg_unsup + 0.55 * ex_sim, 0.85 * ex_sim)
    else:
        fg_prob = fg_unsup
    fg_prob = np.clip(fg_prob, 0.0, 1.0)

    # 4. Superpixel-level pooling for region consistency
    flat_labels = sp_graph.labels.ravel()
    sp_fg = np.bincount(flat_labels, weights=fg_prob.ravel(), minlength=sp_graph.n_segments) / np.maximum(
        sp_graph.sp_areas, 1
    )

    sp_fg_u8 = np.clip(sp_fg * 255.0, 0, 255).astype(np.uint8)
    otsu_sp, _ = cv2.threshold(sp_fg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sp_thresh = max(cfg.fg_sp_fill_threshold * 0.65, float(otsu_sp) / 255.0 * 0.90)
    sp_mask = (sp_fg >= sp_thresh)[sp_graph.labels]

    # 5. Pixel-level adaptive threshold combined with superpixel mask
    fg_u8 = np.clip(fg_prob * 255.0, 0, 255).astype(np.uint8)
    otsu_px, _ = cv2.threshold(fg_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    px_thresh = max(0.24, float(otsu_px) / 255.0 * 0.90)
    px_mask = fg_prob >= px_thresh

    combined = (sp_mask & px_mask) | (fg_prob >= min(0.95, px_thresh + 0.10))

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
