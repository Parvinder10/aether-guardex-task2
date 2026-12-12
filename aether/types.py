"""Typed data structures for AETHER pipeline stages."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class PreprocessedImage:
    bgr: np.ndarray
    rgb: np.ndarray
    lab: np.ndarray         # float32: L in [0,100], a,b in [-128,127]
    hsv: np.ndarray         # uint8 OpenCV HSV: H in [0,179], S,V in [0,255]
    gray: np.ndarray        # uint8
    grad_mag: np.ndarray    # float32 normalised to [0, 1]
    scale_x: float          # orig_w / work_w
    scale_y: float          # orig_h / work_h
    orig_shape: Tuple[int, int]  # (H, W)


@dataclass
class SuperpixelGraph:
    labels: np.ndarray                  # (H, W) int32
    n_segments: int
    sp_lab: np.ndarray                  # (N, 3) float32
    sp_areas: np.ndarray                # (N,) int32
    adjacency: Dict[Tuple[int, int], float]  # (min(u,v), max(u,v)) -> edge weight


@dataclass
class CandidateRegion:
    cid: int
    mask: np.ndarray                    # (H, W) bool in working resolution
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2) in working resolution
    area: int
    centroid: Tuple[float, float]       # (cx, cy)
    source: str = "blob"
    fg_score: float = 1.0


@dataclass
class FeatureVector:
    lab_median: np.ndarray              # (3,)
    lab_iqr: np.ndarray                 # (3,)
    hs_hist: np.ndarray                 # flattened normalised 2D HS hist
    lbp_hist: np.ndarray                # concatenated normalised uniform LBP hist
    hog_hist: np.ndarray                # normalised orientation gradient hist
    circularity: float
    solidity: float
    eccentricity: float
    area: float
    equiv_radius: float


@dataclass
class ExemplarPrototype:
    label: str                          # "apple" or "orange"
    samples: List[FeatureVector]
    mean_lab: np.ndarray
    mean_hs: np.ndarray
    mean_lbp: np.ndarray
    mean_hog: np.ndarray
    mean_radius: float


@dataclass
class EvidenceBreakdown:
    color_apple: float
    color_orange: float
    texture_apple: float
    texture_orange: float
    shape_score: float
    size_apple: float
    size_orange: float
    apple_score: float
    orange_score: float
    margin: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "color_apple": round(float(self.color_apple), 4),
            "color_orange": round(float(self.color_orange), 4),
            "texture_apple": round(float(self.texture_apple), 4),
            "texture_orange": round(float(self.texture_orange), 4),
            "shape_score": round(float(self.shape_score), 4),
            "size_apple": round(float(self.size_apple), 4),
            "size_orange": round(float(self.size_orange), 4),
            "apple_score": round(float(self.apple_score), 4),
            "orange_score": round(float(self.orange_score), 4),
            "margin": round(float(self.margin), 4),
            "reason": self.reason,
        }


@dataclass
class Detection:
    instance_id: int
    label: str                          # "apple", "orange", or "unknown"
    bbox: Tuple[int, int, int, int]     # (x1, y1, x2, y2) in original image coords
    centroid: Tuple[float, float]       # (cx, cy) in original image coords
    area_px: int                        # area in original image coords
    confidence: float                   # uncalibrated heuristic evidence score in [0, 1]
    evidence: EvidenceBreakdown
    work_mask: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": int(self.instance_id),
            "label": self.label,
            "bbox": [int(v) for v in self.bbox],
            "centroid": [round(float(self.centroid[0]), 2), round(float(self.centroid[1]), 2)],
            "area_px": int(self.area_px),
            "evidence_score": round(float(self.confidence), 4),
            "evidence": self.evidence.to_dict(),
        }


@dataclass
class PipelineResult:
    detections: List[Detection]         # accepted apple & orange detections
    uncertain: List[Detection]          # rejected / unknown candidates
    counts: Dict[str, int]
    timing_ms: Dict[str, float]
    image_shape: Tuple[int, int]        # (H, W) of original image

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_shape": [int(self.image_shape[0]), int(self.image_shape[1])],
            "counts": self.counts,
            "timing_ms": {k: round(v, 2) for k, v in self.timing_ms.items()},
            "detections": [d.to_dict() for d in self.detections],
            "uncertain_candidates": [u.to_dict() for u in self.uncertain],
        }
