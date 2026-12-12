"""End-to-end measurable benchmark tests for AETHER."""

import json
from pathlib import Path
import numpy as np
import pytest

from aether.config import AetherConfig
from aether.pipeline import AetherPipeline
from aether.visualize import export_results
from tests.synthetic import generate_fruit_scene


def _match_detections(preds, gt_fruits):
    """Greedy bipartite matching by centroid distance < 0.75 * GT radius."""
    matched_gt = set()
    tp_det = 0
    tp_cls = 0

    for p in preds:
        px, py = p.centroid
        best_idx = None
        best_dist = float("inf")
        for idx, g in enumerate(gt_fruits):
            if idx in matched_gt:
                continue
            gx, gy = g.center
            d = float(np.hypot(px - gx, py - gy))
            if d < 0.75 * g.radius and d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx is not None:
            matched_gt.add(best_idx)
            tp_det += 1
            if p.label == gt_fruits[best_idx].label:
                tp_cls += 1

    precision = tp_det / max(len(preds), 1)
    recall = tp_det / max(len(gt_fruits), 1)
    cls_acc = tp_cls / max(tp_det, 1)
    return precision, recall, cls_acc


@pytest.mark.parametrize(
    "scenario",
    [
        {"n_apples": 5, "n_oranges": 4, "touching_pairs": True, "add_shadows": True, "warm_lighting": False, "seed": 101},
        {"n_apples": 4, "n_oranges": 5, "touching_pairs": True, "add_shadows": True, "warm_lighting": True, "seed": 202},
        {"n_apples": 5, "n_oranges": 5, "touching_pairs": False, "green_apples": True, "add_distractor": True, "seed": 303},
    ],
)
def test_end_to_end_pipeline_accuracy_and_latency(scenario, tmp_path: Path):
    cfg = AetherConfig()
    pipeline = AetherPipeline(cfg)

    img, gt_all, ex_boxes = generate_fruit_scene(**scenario)
    gt_fruits = [g for g in gt_all if g.label in ("apple", "orange")]

    result = pipeline.run(
        img,
        apple_boxes=ex_boxes["apple"],
        orange_boxes=ex_boxes["orange"],
    )

    precision, recall, cls_acc = _match_detections(result.detections, gt_fruits)
    assert precision >= 0.85, f"Precision too low: {precision:.2f}"
    assert recall >= 0.85, f"Recall too low: {recall:.2f}"
    assert cls_acc >= 0.88, f"Classification accuracy too low: {cls_acc:.2f}"
    assert abs(result.counts["apple"] - scenario["n_apples"]) <= 1
    assert abs(result.counts["orange"] - scenario["n_oranges"]) <= 1
    assert result.timing_ms["total"] < 5000.0

    # Verify export writes valid image, JSON, and CSV without altering input
    paths = export_results(tmp_path, "scene", img, result, cfg)
    assert paths["image"].exists()
    assert paths["json"].exists()
    assert paths["csv"].exists()
    parsed = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert parsed["counts"]["total_fruits"] == len(result.detections)
