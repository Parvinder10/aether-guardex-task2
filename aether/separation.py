"""Stage 4: Separate touching fruits using distance transforms, watershed and boundary evidence."""

from dataclasses import dataclass
from typing import List
import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from aether.config import AetherConfig
from aether.types import CandidateRegion, PreprocessedImage


@dataclass
class SeparationCluster:
    """A parent candidate blob and its watershed-proposed sub-regions."""
    parent: CandidateRegion
    ws_labels: np.ndarray               # (H, W) int32, 0 outside parent, 1..K inside
    sub_regions: List[CandidateRegion]


def _mask_to_candidate(
    mask: np.ndarray,
    cid: int,
    source: str,
    fg_score: float,
) -> CandidateRegion:
    ys, xs = np.where(mask)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    area = int(len(xs))
    cx = float(xs.mean())
    cy = float(ys.mean())
    return CandidateRegion(
        cid=cid,
        mask=mask,
        bbox=(x1, y1, x2, y2),
        area=area,
        centroid=(cx, cy),
        source=source,
        fg_score=fg_score,
    )


def separate_touching_candidates(
    candidates: List[CandidateRegion],
    prep: PreprocessedImage,
    cfg: AetherConfig,
) -> List[SeparationCluster]:
    """Propose watershed splits for touching-fruit blobs using boundary-aware EDT."""
    clusters: List[SeparationCluster] = []
    next_cid = 0

    for cand in candidates:
        blob_u8 = cand.mask.astype(np.uint8)

        # Suppress strong internal boundary ridges so packed clusters reveal per-fruit cores
        internal_edges = prep.grad_mag >= 0.28
        core_mask = cand.mask & (~internal_edges)
        # Fall back to raw blob if edge masking erodes too aggressively
        if int(core_mask.sum()) < int(0.35 * cand.area):
            core_u8 = blob_u8
        else:
            core_u8 = core_mask.astype(np.uint8)

        edt = cv2.distanceTransform(core_u8, cv2.DIST_L2, 5)
        edt_smooth = cv2.GaussianBlur(edt, (0, 0), sigmaX=2.0)

        max_edt = float(edt_smooth.max())
        if max_edt < 6.0:
            ws = blob_u8.astype(np.int32)
            sub = _mask_to_candidate(cand.mask, next_cid, "single", cand.fg_score)
            next_cid += 1
            clusters.append(SeparationCluster(parent=cand, ws_labels=ws, sub_regions=[sub]))
            continue

        min_dist = max(cfg.edt_min_distance_px, int(round(0.65 * max_edt)))
        thresh_abs = max(6.0, cfg.edt_min_peak_ratio * max_edt)

        coords = peak_local_max(
            edt_smooth,
            min_distance=min_dist,
            threshold_abs=thresh_abs,
            labels=blob_u8,
            exclude_border=False,
        )

        if len(coords) <= 1:
            ws = blob_u8.astype(np.int32)
            sub = _mask_to_candidate(cand.mask, next_cid, "single", cand.fg_score)
            next_cid += 1
            clusters.append(SeparationCluster(parent=cand, ws_labels=ws, sub_regions=[sub]))
            continue

        # Build marker image for watershed
        markers = np.zeros_like(blob_u8, dtype=np.int32)
        for idx, (py, px) in enumerate(coords, start=1):
            markers[py, px] = idx

        edt_full = cv2.distanceTransform(blob_u8, cv2.DIST_L2, 5)
        edt_norm = edt_full / max(float(edt_full.max()), 1e-6)
        surface = (1.0 - cfg.watershed_grad_weight) * (1.0 - edt_norm) + cfg.watershed_grad_weight * prep.grad_mag
        ws_labels = watershed(surface, markers=markers, mask=cand.mask).astype(np.int32)

        sub_regions: List[CandidateRegion] = []
        min_sub_area = max(80, int(0.12 * cand.area / max(len(coords), 1)))
        for label_id in range(1, len(coords) + 1):
            sub_mask = ws_labels == label_id
            if int(sub_mask.sum()) < min_sub_area:
                continue
            sub_regions.append(_mask_to_candidate(sub_mask, next_cid, "watershed_split", cand.fg_score))
            next_cid += 1

        if not sub_regions:
            ws = blob_u8.astype(np.int32)
            sub = _mask_to_candidate(cand.mask, next_cid, "single", cand.fg_score)
            next_cid += 1
            clusters.append(SeparationCluster(parent=cand, ws_labels=ws, sub_regions=[sub]))
        else:
            clusters.append(SeparationCluster(parent=cand, ws_labels=ws_labels, sub_regions=sub_regions))

    return clusters
