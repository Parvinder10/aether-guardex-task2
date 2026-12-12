"""CLI entrypoint for AETHER fruit detection, separation, and exemplar classification."""

import argparse
from pathlib import Path
import sys
import cv2

from aether.config import AetherConfig
from aether.exemplars import (
    build_exemplars_from_crops,
    load_exemplar_boxes_json,
    select_exemplars_interactive,
)
from aether.pipeline import AetherPipeline
from aether.visualize import export_results, render_annotated_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AETHER: Classical CV fruit detection, separation, and exemplar classification."
    )
    parser.add_argument("image", type=Path, help="Path to input photograph.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save annotated image, JSON, and CSV results (default: outputs/).",
    )
    parser.add_argument(
        "--exemplars",
        type=Path,
        default=None,
        help="Optional JSON file with 'apple' and 'orange' exemplar boxes [[x1,y1,x2,y2], ...].",
    )
    parser.add_argument(
        "--save-exemplars",
        type=Path,
        default=None,
        help="Optional path to save interactively selected exemplar boxes as JSON.",
    )
    parser.add_argument(
        "--apple-crops",
        type=Path,
        nargs="+",
        default=None,
        help="Optional standalone apple reference crop image paths.",
    )
    parser.add_argument(
        "--orange-crops",
        type=Path,
        nargs="+",
        default=None,
        help="Optional standalone orange reference crop image paths.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated output image in an OpenCV window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.exists():
        print(f"Error: Input image not found: {args.image}", file=sys.stderr)
        return 1

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"Error: Failed to decode image (unsupported or corrupt file): {args.image}", file=sys.stderr)
        return 1

    cfg = AetherConfig()
    pipeline = AetherPipeline(cfg)

    try:
        if args.apple_crops and args.orange_crops:
            prototypes = build_exemplars_from_crops(args.apple_crops, args.orange_crops, cfg)
            result = pipeline.run(bgr, prototypes=prototypes)
        elif args.apple_crops or args.orange_crops:
            print("Error: Both --apple-crops and --orange-crops must be provided together.", file=sys.stderr)
            return 1
        elif args.exemplars is not None:
            apple_boxes, orange_boxes = load_exemplar_boxes_json(args.exemplars)
            result = pipeline.run(bgr, apple_boxes=apple_boxes, orange_boxes=orange_boxes)
        else:
            apple_boxes, orange_boxes = select_exemplars_interactive(bgr, save_path=args.save_exemplars)
            result = pipeline.run(bgr, apple_boxes=apple_boxes, orange_boxes=orange_boxes)
    except Exception as exc:
        print(f"Error during AETHER execution: {exc}", file=sys.stderr)
        return 1

    paths = export_results(args.output_dir, args.image.stem, bgr, result, cfg)

    c = result.counts
    print("=== AETHER Results ===")
    print(f"Image: {args.image} ({result.image_shape[1]}x{result.image_shape[0]})")
    print(
        f"Counts -> Apples: {c['apple']} | Oranges: {c['orange']} | "
        f"Total Fruits: {c['total_fruits']} | Uncertain: {c['uncertain']}"
    )
    print(f"Total CPU time: {result.timing_ms['total']:.1f} ms")
    print("Detections:")
    for d in result.detections:
        print(
            f"  #{d.instance_id} {d.label:<6} | bbox={d.bbox} | "
            f"evidence={d.confidence:.3f} | margin={d.evidence.margin:.3f}"
        )
    if result.uncertain:
        print("Uncertain / Rejected:")
        for u in result.uncertain:
            print(
                f"  #{u.instance_id} unknown | bbox={u.bbox} | "
                f"evidence={u.confidence:.3f} | reason={u.evidence.reason}"
            )
    print(f"Saved: {paths['image']}, {paths['json']}, {paths['csv']}")

    if args.show:
        vis = render_annotated_image(bgr, result, cfg)
        cv2.imshow("AETHER Output", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
