"""Procedural synthetic fruit scene generator for measurable AETHER testing."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import cv2
import numpy as np


@dataclass
class GroundTruthObject:
    label: str  # "apple", "orange", or "distractor"
    center: Tuple[int, int]
    radius: int
    bbox: Tuple[int, int, int, int]
    mask: np.ndarray


def generate_fruit_scene(
    width: int = 800,
    height: int = 600,
    n_apples: int = 5,
    n_oranges: int = 4,
    touching_pairs: bool = True,
    add_shadows: bool = True,
    add_highlights: bool = True,
    add_distractor: bool = False,
    warm_lighting: bool = False,
    green_apples: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, List[GroundTruthObject], Dict[str, List[Tuple[int, int, int, int]]]]:
    """Generate a synthetic BGR scene with known ground truth and exemplar boxes."""
    rng = np.random.default_rng(seed)

    # Neutral or slightly textured tabletop background
    bg = np.full((height, width, 3), (215, 220, 224), dtype=np.float32)
    noise = rng.normal(0, 3.0, size=(height, width, 3)).astype(np.float32)
    bg = np.clip(bg + noise, 0, 255)

    gt_objects: List[GroundTruthObject] = []
    centers: List[Tuple[int, int, int, str]] = []

    base_r = 44

    # Place fruits on a jittered grid so we can control touching pairs deterministically
    total = n_apples + n_oranges
    cols = 4
    rows = max(2, (total + cols - 1) // cols)
    cell_w = (width - 140) // cols
    cell_h = (height - 140) // rows

    labels = ["apple"] * n_apples + ["orange"] * n_oranges
    rng.shuffle(labels)

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= total:
                break
            cx = 95 + c * cell_w + int(rng.integers(-12, 13))
            cy = 95 + r * cell_h + int(rng.integers(-12, 13))
            rad = int(base_r + rng.integers(-4, 5))
            centers.append((cx, cy, rad, labels[idx]))
            idx += 1

    # Force first two fruits to touch if requested
    if touching_pairs and len(centers) >= 2:
        cx0, cy0, r0, l0 = centers[0]
        _, _, r1, l1 = centers[1]
        centers[1] = (cx0 + r0 + r1 - 6, cy0 + 4, r1, l1)

    yy, xx = np.mgrid[0:height, 0:width]

    # 1. Draw cast shadows first
    if add_shadows:
        for cx, cy, rad, _ in centers:
            sx, sy = cx + 12, cy + 14
            dist = np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)
            shadow = np.clip(1.0 - 0.35 * np.exp(-((dist / (rad * 1.05)) ** 4)), 0.62, 1.0)
            bg *= shadow[..., None]

    # 2. Draw fruits with 3D shading, peel texture, and specular highlights
    img = bg.copy()
    apple_boxes: List[Tuple[int, int, int, int]] = []
    orange_boxes: List[Tuple[int, int, int, int]] = []

    for cx, cy, rad, label in centers:
        dx = (xx - cx).astype(np.float32)
        dy = (yy - cy).astype(np.float32)
        dist = np.sqrt(dx * dx + dy * dy)
        mask = dist <= rad

        # 3D Lambertian-like shading (light from top-left)
        nx = dx / max(rad, 1)
        ny = dy / max(rad, 1)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, 1.0))
        lambert = np.clip(0.55 + 0.50 * (-0.45 * nx - 0.45 * ny + 0.77 * nz), 0.35, 1.15)

        if label == "apple":
            if green_apples:
                base_bgr = np.array([55.0, 175.0, 85.0], dtype=np.float32)
            else:
                base_bgr = np.array([38.0, 42.0, 205.0], dtype=np.float32)
            # Smooth waxy skin
            tex = rng.normal(0, 2.0, size=(height, width, 1)).astype(np.float32)
        else:
            # Orange with dimpled citrus peel texture
            base_bgr = np.array([25.0, 130.0, 240.0], dtype=np.float32)
            dimple = 8.0 * np.sin(xx * 0.9) * np.sin(yy * 0.9) + rng.normal(0, 4.5, size=(height, width))
            tex = dimple[..., None].astype(np.float32)

        fruit_rgb = base_bgr[None, None, :] * lambert[..., None] + tex

        if add_highlights:
            hx, hy = cx - int(0.32 * rad), cy - int(0.32 * rad)
            hdist = np.sqrt((xx - hx) ** 2 + (yy - hy) ** 2)
            spec = np.exp(-((hdist / (0.18 * rad)) ** 2)) * (135.0 if label == "apple" else 65.0)
            fruit_rgb += spec[..., None]

        fruit_rgb = np.clip(fruit_rgb, 0, 255)
        img[mask] = fruit_rgb[mask]

        ys, xs = np.where(mask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        gt_objects.append(GroundTruthObject(label=label, center=(cx, cy), radius=rad, bbox=bbox, mask=mask))
        if label == "apple":
            apple_boxes.append(bbox)
        else:
            orange_boxes.append(bbox)

    # 3. Optional non-fruit distractor (e.g. blue rectangular/irregular block)
    if add_distractor:
        dx1, dy1, dx2, dy2 = width - 110, height - 95, width - 35, height - 35
        dmask = np.zeros((height, width), dtype=bool)
        dmask[dy1:dy2, dx1:dx2] = True
        img[dmask] = np.array([185.0, 95.0, 45.0], dtype=np.float32)
        gt_objects.append(
            GroundTruthObject(
                label="distractor",
                center=((dx1 + dx2) // 2, (dy1 + dy2) // 2),
                radius=35,
                bbox=(dx1, dy1, dx2, dy2),
                mask=dmask,
            )
        )

    if warm_lighting:
        # Simulate warm tungsten colour cast
        img *= np.array([0.82, 0.96, 1.15], dtype=np.float32)[None, None, :]

    bgr_u8 = np.clip(img, 0, 255).astype(np.uint8)
    exemplars = {
        "apple": apple_boxes[:1],
        "orange": orange_boxes[:1],
    }
    return bgr_u8, gt_objects, exemplars
