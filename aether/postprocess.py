"""Stage 9: Remove duplicate detections and verify instance separation."""

from typing import List, Tuple
import numpy as np

from aether.config import AetherConfig
from aether.types import Detection, PreprocessedImage


def _mask_overlap(mask_a: np.ndarray, mask_b: np.ndarray) -> Tuple[float, float]:
    """Return (IoU, containment) between two boolean masks."""
    inter = int(np.logical_and(mask_a, mask_b).sum())
    if inter == 0:
        return 0.0, 0.0
    area_a = int(mask_a.sum())
    area_b = int(mask_b.sum())
    union = area_a + area_b - inter
    iou = inter / float(max(union, 1))
    containment = inter / float(max(min(area_a, area_b), 1))
    return float(iou), float(containment)


def deduplicate_and_verify(
    detections: List[Detection],
    prep: PreprocessedImage,
    cfg: AetherConfig,
) -> List[Detection]:
    """Suppress duplicate/overlapping masks and enforce disjoint instance separation."""
    if not detections:
        return []

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[Detection] = []

    for cand in ordered:
        if cand.work_mask is None:
            kept.append(cand)
            continue

        is_dup = False
        for prev in kept:
            if prev.work_mask is None:
                continue
            iou, cont = _mask_overlap(cand.work_mask, prev.work_mask)
            if iou > cfg.dedup_iou_threshold or cont > cfg.dedup_containment_threshold:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)

    # Enforce strict pixel-level separation between kept instances
    claimed = np.zeros(prep.gray.shape, dtype=bool)
    verified: List[Detection] = []
    orig_h, orig_w = prep.orig_shape

    for idx, det in enumerate(kept, start=1):
        if det.work_mask is not None:
            clean_mask = det.work_mask & (~claimed)
            if int(clean_mask.sum()) < 40:
                continue
            claimed |= clean_mask
            ys, xs = np.where(clean_mask)
            wx1, wx2 = int(xs.min()), int(xs.max()) + 1
            wy1, wy2 = int(ys.min()), int(ys.max()) + 1
            bbox = (
                max(0, int(round(wx1 * prep.scale_x))),
                max(0, int(round(wy1 * prep.scale_y))),
                min(orig_w, int(round(wx2 * prep.scale_x))),
                min(orig_h, int(round(wy2 * prep.scale_y))),
            )
            centroid = (
                float(xs.mean() * prep.scale_x),
                float(ys.mean() * prep.scale_y),
            )
            area_px = int(round(float(clean_mask.sum()) * prep.scale_x * prep.scale_y))
            det = Detection(
                instance_id=idx,
                label=det.label,
                bbox=bbox,
                centroid=centroid,
                area_px=area_px,
                confidence=det.confidence,
                evidence=det.evidence,
                work_mask=clean_mask,
            )
        else:
            det.instance_id = idx
        verified.append(det)

    return verified
