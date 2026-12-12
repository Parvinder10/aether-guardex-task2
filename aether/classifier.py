"""Stage 8: Transparent multi-evidence classification and unknown/ambiguous rejection."""

from typing import Dict, Tuple
import numpy as np

from aether.config import AetherConfig
from aether.types import EvidenceBreakdown, ExemplarPrototype, FeatureVector


def _bhattacharyya_sim(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.clip(np.sum(np.sqrt(np.maximum(p, 0.0) * np.maximum(q, 0.0))), 0.0, 1.0))


def _chi2_sim(p: np.ndarray, q: np.ndarray) -> float:
    denom = p + q + 1e-8
    chi2 = 0.5 * float(np.sum(((p - q) ** 2) / denom))
    return float(np.exp(-chi2 * 4.0))


def _cosine_sim(p: np.ndarray, q: np.ndarray) -> float:
    np_p = float(np.linalg.norm(p))
    np_q = float(np.linalg.norm(q))
    if np_p <= 1e-8 or np_q <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(p, q) / (np_p * np_q), 0.0, 1.0))


def _lab_similarity(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    # Weight chromaticity (a*, b*) higher than lightness (L*) for illumination robustness
    dl = 0.35 * (lab_a[0] - lab_b[0])
    da = lab_a[1] - lab_b[1]
    db = lab_a[2] - lab_b[2]
    dist = float(np.sqrt(dl * dl + da * da + db * db))
    return float(np.exp(-dist / 26.0))


def _prototype_similarity(
    feat: FeatureVector,
    proto: ExemplarPrototype,
) -> Tuple[float, float, float]:
    """Return (color_sim, texture_sim, size_sim) against the best-matching sample and mean prototype."""
    # Compare against both mean prototype and nearest exemplar sample (handles multi-colour apples, e.g. red + green)
    col_mean = 0.55 * _bhattacharyya_sim(feat.hs_hist, proto.mean_hs) + 0.45 * _lab_similarity(
        feat.lab_median, proto.mean_lab
    )
    col_best = max(
        0.55 * _bhattacharyya_sim(feat.hs_hist, s.hs_hist)
        + 0.45 * _lab_similarity(feat.lab_median, s.lab_median)
        for s in proto.samples
    )
    color_sim = 0.4 * col_mean + 0.6 * col_best

    tex_mean = 0.70 * _chi2_sim(feat.lbp_hist, proto.mean_lbp) + 0.30 * _cosine_sim(
        feat.hog_hist, proto.mean_hog
    )
    tex_best = max(
        0.70 * _chi2_sim(feat.lbp_hist, s.lbp_hist) + 0.30 * _cosine_sim(feat.hog_hist, s.hog_hist)
        for s in proto.samples
    )
    texture_sim = 0.4 * tex_mean + 0.6 * tex_best

    size_diff = abs(feat.equiv_radius - proto.mean_radius) / max(proto.mean_radius, 10.0)
    size_sim = float(np.exp(-1.5 * size_diff))

    return float(color_sim), float(texture_sim), float(size_sim)


def classify_candidate(
    feat: FeatureVector,
    prototypes: Dict[str, ExemplarPrototype],
    cfg: AetherConfig,
) -> Tuple[str, float, EvidenceBreakdown]:
    """Classify a candidate as 'apple', 'orange', or 'unknown' with transparent evidence."""
    shape_score = float(np.clip(0.55 * feat.circularity + 0.45 * feat.solidity, 0.0, 1.0))

    col_a, tex_a, size_a = _prototype_similarity(feat, prototypes["apple"])
    col_o, tex_o, size_o = _prototype_similarity(feat, prototypes["orange"])

    apple_score = (
        cfg.weight_color * col_a
        + cfg.weight_texture * tex_a
        + cfg.weight_shape * shape_score
        + cfg.weight_size * size_a
    )
    orange_score = (
        cfg.weight_color * col_o
        + cfg.weight_texture * tex_o
        + cfg.weight_shape * shape_score
        + cfg.weight_size * size_o
    )

    best_score = max(apple_score, orange_score)
    margin = abs(apple_score - orange_score)
    min_proto_radius = min(prototypes["apple"].mean_radius, prototypes["orange"].mean_radius)

    # Reject geometrically invalid, undersized, or ambiguous/low-evidence regions
    if feat.equiv_radius < cfg.min_relative_radius * min_proto_radius:
        label = "unknown"
        reason = f"rejected_size(r={feat.equiv_radius:.1f}<{cfg.min_relative_radius * min_proto_radius:.1f})"
    elif feat.solidity < cfg.min_candidate_solidity or feat.circularity < cfg.min_candidate_circularity:
        label = "unknown"
        reason = f"rejected_shape(circ={feat.circularity:.2f},sol={feat.solidity:.2f})"
    elif best_score < cfg.min_confidence_threshold:
        label = "unknown"
        reason = f"rejected_low_evidence(best={best_score:.2f}<{cfg.min_confidence_threshold:.2f})"
    elif margin < cfg.min_class_margin:
        label = "unknown"
        reason = f"rejected_ambiguous(margin={margin:.2f}<{cfg.min_class_margin:.2f})"
    else:
        label = "apple" if apple_score >= orange_score else "orange"
        reason = f"accepted_{label}"

    breakdown = EvidenceBreakdown(
        color_apple=col_a,
        color_orange=col_o,
        texture_apple=tex_a,
        texture_orange=tex_o,
        shape_score=shape_score,
        size_apple=size_a,
        size_orange=size_o,
        apple_score=apple_score,
        orange_score=orange_score,
        margin=margin,
        reason=reason,
    )
    return label, float(best_score), breakdown
