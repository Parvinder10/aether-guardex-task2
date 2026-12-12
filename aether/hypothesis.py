"""Stage 5: Evaluate competing merge/split hypotheses rather than blindly accepting segmentation."""

from typing import List, Tuple
import cv2
import numpy as np

from aether.config import AetherConfig
from aether.separation import SeparationCluster, _mask_to_candidate
from aether.types import CandidateRegion, PreprocessedImage


def _shape_metrics(mask: np.ndarray) -> Tuple[float, float]:
    """Return (circularity, solidity) for a boolean mask."""
    u8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    if area <= 0.0 or perim <= 1e-6:
        return 0.0, 0.0
    circularity = min(1.0, (4.0 * np.pi * area) / (perim * perim))
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.convexHull(cnt).shape[0] and cv2.contourArea(hull))
    solidity = min(1.0, area / max(hull_area, 1e-6))
    return float(circularity), float(solidity)


def _seam_mask(mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    k = np.ones((5, 5), dtype=np.uint8)
    dil_a = cv2.dilate(mask_a.astype(np.uint8), k) > 0
    dil_b = cv2.dilate(mask_b.astype(np.uint8), k) > 0
    return dil_a & dil_b


def _should_merge_pair(
    a: CandidateRegion,
    b: CandidateRegion,
    prep: PreprocessedImage,
    median_radius: float,
    cfg: AetherConfig,
) -> Tuple[bool, float]:
    """Compare split vs. merge hypothesis for two adjacent sub-regions.

    Returns (should_merge, split_advantage).
    """
    seam = _seam_mask(a.mask, b.mask)
    if int(seam.sum()) < 4:
        # Not actually touching
        return False, 1.0

    # 1. Scale consistency: reject tiny fragments
    rad_a = np.sqrt(a.area / np.pi)
    rad_b = np.sqrt(b.area / np.pi)
    if min(rad_a, rad_b) < cfg.min_fragment_scale_ratio * median_radius:
        return True, -1.0

    # 2. Boundary gradient evidence along the watershed seam
    seam_grads = prep.grad_mag[seam]
    seam_edge_strength = float(0.5 * np.mean(seam_grads) + 0.5 * np.percentile(seam_grads, 80))

    # 3. Geometric evidence: split vs. merged circularity & solidity
    circ_a, sol_a = _shape_metrics(a.mask)
    circ_b, sol_b = _shape_metrics(b.mask)
    merged_mask = a.mask | b.mask
    circ_m, sol_m = _shape_metrics(merged_mask)

    mean_split_geom = 0.5 * (0.5 * (circ_a + sol_a) + 0.5 * (circ_b + sol_b))
    merged_geom = 0.5 * (circ_m + sol_m)
    geom_gain = mean_split_geom - merged_geom

    # Strong penalty if merged object is already a clean convex circle
    if circ_m >= 0.80 and sol_m >= 0.92 and seam_edge_strength < 0.35:
        return True, -0.5

    # 4. Appearance difference across the cut (e.g. apple vs orange)
    lab_a = np.median(prep.lab[a.mask], axis=0)
    lab_b = np.median(prep.lab[b.mask], axis=0)
    delta_e = float(np.linalg.norm(lab_a - lab_b)) / 35.0
    app_diff = min(1.0, delta_e)

    # Combine split evidence vs. neutral merge baseline (0.28)
    split_score = (
        cfg.split_boundary_grad_weight * seam_edge_strength
        + cfg.split_geometry_weight * np.clip(0.5 + geom_gain * 2.0, 0.0, 1.0)
        + cfg.split_appearance_weight * app_diff
    )
    merge_baseline = 0.28 + (0.12 if sol_m > 0.90 else 0.0)
    split_advantage = split_score - merge_baseline
    should_merge = split_advantage < cfg.split_accept_margin
    return should_merge, float(split_advantage)


def evaluate_hypotheses(
    clusters: List[SeparationCluster],
    prep: PreprocessedImage,
    cfg: AetherConfig,
) -> List[CandidateRegion]:
    """Resolve merge/split hypotheses across all watershed clusters."""
    # Estimate reference fruit radius from well-formed candidates
    radii: List[float] = []
    for cl in clusters:
        for sr in cl.sub_regions:
            circ, sol = _shape_metrics(sr.mask)
            if circ >= 0.55 and sol >= 0.80:
                radii.append(float(np.sqrt(sr.area / np.pi)))
    if not radii:
        for cl in clusters:
            for sr in cl.sub_regions:
                radii.append(float(np.sqrt(sr.area / np.pi)))
    median_radius = float(np.median(radii)) if radii else 24.0

    resolved: List[CandidateRegion] = []
    next_cid = 0

    for cl in clusters:
        regions = list(cl.sub_regions)
        if len(regions) == 1:
            r = regions[0]
            resolved.append(
                CandidateRegion(
                    cid=next_cid,
                    mask=r.mask,
                    bbox=r.bbox,
                    area=r.area,
                    centroid=r.centroid,
                    source=r.source,
                    fg_score=r.fg_score,
                )
            )
            next_cid += 1
            continue

        # Greedily merge weakest-split adjacent pairs until all remaining splits are justified
        changed = True
        while changed and len(regions) > 1:
            changed = False
            best_merge_pair = None
            worst_advantage = float("inf")

            for i in range(len(regions)):
                for j in range(i + 1, len(regions)):
                    should_merge, adv = _should_merge_pair(
                        regions[i], regions[j], prep, median_radius, cfg
                    )
                    if should_merge and adv < worst_advantage:
                        worst_advantage = adv
                        best_merge_pair = (i, j)

            if best_merge_pair is not None:
                i, j = best_merge_pair
                merged_mask = regions[i].mask | regions[j].mask
                fg_avg = 0.5 * (regions[i].fg_score + regions[j].fg_score)
                merged_cand = _mask_to_candidate(merged_mask, -1, "merged", fg_avg)
                regions = [r for idx, r in enumerate(regions) if idx not in (i, j)]
                regions.append(merged_cand)
                changed = True

        for r in regions:
            resolved.append(
                CandidateRegion(
                    cid=next_cid,
                    mask=r.mask,
                    bbox=r.bbox,
                    area=r.area,
                    centroid=r.centroid,
                    source=r.source,
                    fg_score=r.fg_score,
                )
            )
            next_cid += 1

    return resolved
