"""Stage 7: User-selected apple and orange exemplar handling."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from aether.config import AetherConfig
from aether.features import compute_global_texture_maps, extract_features
from aether.preprocess import preprocess_image
from aether.types import CandidateRegion, ExemplarPrototype, FeatureVector, PreprocessedImage


def _box_to_elliptical_mask(
    shape: Tuple[int, int],
    box: Tuple[int, int, int, int],
) -> np.ndarray:
    """Create an elliptical foreground mask inside a user-drawn bounding box."""
    h, w = shape
    x1, y1, x2, y2 = box
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 2, min(w, int(x2)))
    y2 = max(y1 + 2, min(h, int(y2)))

    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(round(0.5 * (x1 + x2)))
    cy = int(round(0.5 * (y1 + y2)))
    ax = max(2, int(round(0.45 * (x2 - x1))))
    ay = max(2, int(round(0.45 * (y2 - y1))))
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 1, -1)
    return mask > 0


def _aggregate_prototype(label: str, samples: List[FeatureVector]) -> ExemplarPrototype:
    if not samples:
        raise ValueError(f"At least one exemplar is required for class '{label}'.")
    mean_lab = np.mean([s.lab_median for s in samples], axis=0).astype(np.float32)
    mean_hs = np.mean([s.hs_hist for s in samples], axis=0).astype(np.float32)
    mean_hs /= max(float(mean_hs.sum()), 1e-6)
    mean_lbp = np.mean([s.lbp_hist for s in samples], axis=0).astype(np.float32)
    mean_lbp /= max(float(mean_lbp.sum()), 1e-6)
    mean_hog = np.mean([s.hog_hist for s in samples], axis=0).astype(np.float32)
    mean_hog /= max(float(mean_hog.sum()), 1e-6)
    mean_radius = float(np.mean([s.equiv_radius for s in samples]))
    return ExemplarPrototype(
        label=label,
        samples=samples,
        mean_lab=mean_lab,
        mean_hs=mean_hs,
        mean_lbp=mean_lbp,
        mean_hog=mean_hog,
        mean_radius=mean_radius,
    )


def build_exemplars_from_boxes(
    prep: PreprocessedImage,
    apple_boxes: Sequence[Tuple[int, int, int, int]],
    orange_boxes: Sequence[Tuple[int, int, int, int]],
    cfg: AetherConfig,
    texture_maps=None,
    boxes_in_orig_coords: bool = True,
) -> Dict[str, ExemplarPrototype]:
    """Build apple and orange ExemplarPrototypes from bounding boxes."""
    if texture_maps is None:
        texture_maps = compute_global_texture_maps(prep, cfg)

    h, w = prep.gray.shape
    sx = prep.scale_x if boxes_in_orig_coords else 1.0
    sy = prep.scale_y if boxes_in_orig_coords else 1.0

    prototypes: Dict[str, ExemplarPrototype] = {}
    for label, boxes in [("apple", apple_boxes), ("orange", orange_boxes)]:
        samples: List[FeatureVector] = []
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            wx1 = int(round(x1 / sx))
            wy1 = int(round(y1 / sy))
            wx2 = int(round(x2 / sx))
            wy2 = int(round(y2 / sy))
            mask = _box_to_elliptical_mask((h, w), (wx1, wy1, wx2, wy2))
            area = int(mask.sum())
            if area < 20:
                continue
            cand = CandidateRegion(
                cid=idx,
                mask=mask,
                bbox=(max(0, wx1), max(0, wy1), min(w, wx2), min(h, wy2)),
                area=area,
                centroid=(0.5 * (wx1 + wx2), 0.5 * (wy1 + wy2)),
                source="exemplar",
            )
            samples.append(extract_features(cand, prep, cfg, texture_maps=texture_maps))
        prototypes[label] = _aggregate_prototype(label, samples)

    return prototypes


def build_exemplars_from_crops(
    apple_crop_paths: Sequence[Path],
    orange_crop_paths: Sequence[Path],
    cfg: AetherConfig,
) -> Dict[str, ExemplarPrototype]:
    """Build apple and orange ExemplarPrototypes from standalone reference crop images."""
    prototypes: Dict[str, ExemplarPrototype] = {}
    for label, paths in [("apple", apple_crop_paths), ("orange", orange_crop_paths)]:
        samples: List[FeatureVector] = []
        for idx, p in enumerate(paths):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Could not read exemplar crop image: {p}")
            prep_crop = preprocess_image(img, cfg)
            h, w = prep_crop.gray.shape
            mask = _box_to_elliptical_mask((h, w), (0, 0, w, h))
            cand = CandidateRegion(
                cid=idx,
                mask=mask,
                bbox=(0, 0, w, h),
                area=int(mask.sum()),
                centroid=(w * 0.5, h * 0.5),
                source="exemplar_crop",
            )
            samples.append(extract_features(cand, prep_crop, cfg))
        prototypes[label] = _aggregate_prototype(label, samples)
    return prototypes


def load_exemplar_boxes_json(json_path: Path) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """Load apple and orange exemplar boxes [x1, y1, x2, y2] from a JSON file."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    apple_boxes = [tuple(int(v) for v in b) for b in data.get("apple", [])]
    orange_boxes = [tuple(int(v) for v in b) for b in data.get("orange", [])]
    if not apple_boxes or not orange_boxes:
        raise ValueError("Exemplar JSON must contain non-empty 'apple' and 'orange' box lists.")
    return apple_boxes, orange_boxes


def save_exemplar_boxes_json(
    json_path: Path,
    apple_boxes: Sequence[Tuple[int, int, int, int]],
    orange_boxes: Sequence[Tuple[int, int, int, int]],
) -> None:
    """Save selected exemplar boxes to JSON for reproducibility."""
    payload = {
        "apple": [list(b) for b in apple_boxes],
        "orange": [list(b) for b in orange_boxes],
    }
    Path(json_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def select_exemplars_interactive(
    bgr_orig: np.ndarray,
    save_path: Optional[Path] = None,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """OpenCV interactive ROI selector for apple and orange exemplars."""
    h, w = bgr_orig.shape[:2]
    max_disp = 1100
    disp_scale = min(1.0, max_disp / float(max(h, w)))
    disp_w = max(1, int(round(w * disp_scale)))
    disp_h = max(1, int(round(h * disp_scale)))
    disp_img = cv2.resize(bgr_orig, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    def _select_class(cls_name: str, color: Tuple[int, int, int]) -> List[Tuple[int, int, int, int]]:
        boxes: List[Tuple[int, int, int, int]] = []
        canvas = disp_img.copy()
        win = f"AETHER Exemplar Selection - {cls_name.upper()}"
        while True:
            overlay = canvas.copy()
            msg = (
                f"Draw {cls_name.upper()} box(es), press ENTER/SPACE to add. "
                f"Selected: {len(boxes)}. Press ESC/Q when done."
            )
            cv2.rectangle(overlay, (0, 0), (disp_w, 34), (25, 25, 25), -1)
            cv2.putText(overlay, msg, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            roi = cv2.selectROI(win, overlay, showCrosshair=True, fromCenter=False)
            rx, ry, rw, rh = [int(v) for v in roi]
            if rw <= 2 or rh <= 2:
                if boxes:
                    break
                continue
            x1 = int(round(rx / disp_scale))
            y1 = int(round(ry / disp_scale))
            x2 = int(round((rx + rw) / disp_scale))
            y2 = int(round((ry + rh) / disp_scale))
            boxes.append((x1, y1, x2, y2))
            cv2.rectangle(canvas, (rx, ry), (rx + rw, ry + rh), color, 2)
            cv2.putText(canvas, f"{cls_name} #{len(boxes)}", (rx, max(16, ry - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        cv2.destroyWindow(win)
        return boxes

    apple_boxes = _select_class("apple", (40, 40, 230))
    orange_boxes = _select_class("orange", (0, 140, 255))

    if save_path is not None:
        save_exemplar_boxes_json(save_path, apple_boxes, orange_boxes)

    return apple_boxes, orange_boxes
