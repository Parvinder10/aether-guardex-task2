"""Visualisation and structured JSON/CSV export for AETHER."""

import csv
import json
from pathlib import Path
from typing import Dict
import cv2
import numpy as np

from aether.config import AetherConfig
from aether.types import PipelineResult


def render_annotated_image(
    bgr_orig: np.ndarray,
    result: PipelineResult,
    cfg: AetherConfig,
    show_uncertain: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, labels, evidence scores, and count banner on a copy of the image."""
    vis = bgr_orig.copy()
    h, w = vis.shape[:2]

    def _draw_det(det, color: tuple, prefix: str = ""):
        x1, y1, x2, y2 = det.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, cfg.box_thickness)
        tag = f"{prefix}{det.label} #{det.instance_id} ({det.confidence:.2f})"
        (tw, th), baseline = cv2.getTextSize(
            tag, cv2.FONT_HERSHEY_SIMPLEX, cfg.font_scale, 1
        )
        ty1 = max(38, y1 - th - baseline - 6)
        cv2.rectangle(vis, (x1, ty1), (x1 + tw + 8, ty1 + th + baseline + 6), color, -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 4, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            cfg.font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for det in result.detections:
        col = cfg.color_apple if det.label == "apple" else cfg.color_orange
        _draw_det(det, col)

    if show_uncertain:
        for u in result.uncertain:
            _draw_det(u, cfg.color_unknown, prefix="[?] ")

    # Top summary banner
    c = result.counts
    banner = (
        f"AETHER | Apples: {c['apple']} | Oranges: {c['orange']} | "
        f"Total Fruits: {c['total_fruits']} | Uncertain: {c['uncertain']}"
    )
    cv2.rectangle(vis, (0, 0), (w, 34), (25, 25, 25), -1)
    cv2.putText(
        vis,
        banner,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis


def export_results(
    output_dir: Path,
    stem: str,
    bgr_orig: np.ndarray,
    result: PipelineResult,
    cfg: AetherConfig,
) -> Dict[str, Path]:
    """Save annotated image, JSON report, and CSV table into output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_path = output_dir / f"{stem}_annotated.png"
    json_path = output_dir / f"{stem}_results.json"
    csv_path = output_dir / f"{stem}_results.csv"

    annotated = render_annotated_image(bgr_orig, result, cfg)
    cv2.imwrite(str(img_path), annotated)

    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    all_rows = result.detections + result.uncertain
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "instance_id",
            "label",
            "x1",
            "y1",
            "x2",
            "y2",
            "centroid_x",
            "centroid_y",
            "area_px",
            "evidence_score",
            "apple_score",
            "orange_score",
            "margin",
            "reason",
        ])
        for d in all_rows:
            ev = d.evidence
            writer.writerow([
                d.instance_id,
                d.label,
                d.bbox[0],
                d.bbox[1],
                d.bbox[2],
                d.bbox[3],
                round(d.centroid[0], 2),
                round(d.centroid[1], 2),
                d.area_px,
                round(d.confidence, 4),
                round(ev.apple_score, 4),
                round(ev.orange_score, 4),
                round(ev.margin, 4),
                ev.reason,
            ])

    return {"image": img_path, "json": json_path, "csv": csv_path}
