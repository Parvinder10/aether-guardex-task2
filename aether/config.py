"""Configuration parameters for AETHER classical computer vision pipeline."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class AetherConfig:
    # 1. Preprocessing & illumination normalisation
    max_long_edge: int = 960
    shades_of_gray_p: int = 6  # Minkowski norm p=6 (between Gray-World p=1 and Max-RGB p=inf)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    bilateral_d: int = 7
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0

    # 2. SLIC superpixels & Region Adjacency Graph
    slic_n_segments: int = 550
    slic_compactness: float = 14.0
    slic_sigma: float = 1.0
    rag_color_weight: float = 0.65
    rag_edge_weight: float = 0.35

    # 3. Foreground & candidate generation
    min_fruit_area_ratio: float = 0.0025  # Relative to working image area
    max_fruit_area_ratio: float = 0.35
    fg_chroma_weight: float = 0.45
    fg_sat_weight: float = 0.35
    fg_edge_weight: float = 0.20
    fg_sp_fill_threshold: float = 0.45
    morph_close_kernel: int = 7
    morph_open_kernel: int = 5

    # 4. Touching fruit separation (distance transform + watershed)
    edt_min_peak_ratio: float = 0.32  # Minimum peak height relative to local max
    edt_min_distance_px: int = 18     # Floor on minimum distance between peaks
    watershed_grad_weight: float = 0.55

    # 5. Merge / split hypothesis evaluation
    min_circularity_single: float = 0.52
    min_solidity_single: float = 0.78
    split_boundary_grad_weight: float = 0.45
    split_geometry_weight: float = 0.35
    split_appearance_weight: float = 0.20
    split_accept_margin: float = 0.02
    min_fragment_scale_ratio: float = 0.38  # Fragment radius >= 0.38 * median radius

    # 6. Feature extraction
    hs_bins: Tuple[int, int] = (24, 16)
    lbp_radius_small: int = 1
    lbp_radius_large: int = 2
    lbp_points: int = 8
    hog_orientations: int = 8

    # 7 & 8. Classification & unknown rejection
    weight_color: float = 0.55
    weight_texture: float = 0.25
    weight_shape: float = 0.12
    weight_size: float = 0.08
    min_confidence_threshold: float = 0.44
    min_class_margin: float = 0.05
    min_candidate_solidity: float = 0.68
    min_candidate_circularity: float = 0.34
    min_relative_radius: float = 0.48

    # 9. Deduplication & separation verification
    dedup_iou_threshold: float = 0.30
    dedup_containment_threshold: float = 0.65

    # Output rendering
    box_thickness: int = 2
    font_scale: float = 0.55
    color_apple: Tuple[int, int, int] = (40, 40, 230)      # BGR red
    color_orange: Tuple[int, int, int] = (0, 140, 255)     # BGR orange
    color_unknown: Tuple[int, int, int] = (180, 180, 180)  # BGR gray
