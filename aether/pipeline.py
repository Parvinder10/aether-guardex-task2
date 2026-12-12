"""End-to-end AETHER pipeline orchestrator."""

import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from aether.candidates import generate_candidates
from aether.classifier import classify_candidate
from aether.config import AetherConfig
from aether.exemplars import build_exemplars_from_boxes
from aether.features import compute_global_texture_maps, extract_features
from aether.hypothesis import evaluate_hypotheses
from aether.postprocess import deduplicate_and_verify
from aether.preprocess import preprocess_image
from aether.separation import separate_touching_candidates
from aether.superpixels import build_superpixel_graph
from aether.types import Detection, ExemplarPrototype, PipelineResult


class AetherPipeline:
    """Classical CV pipeline for fruit detection, separation, and exemplar-driven classification."""

    def __init__(self, cfg: Optional[AetherConfig] = None) -> None:
        self.cfg = cfg or AetherConfig()

    def run(
        self,
        bgr_orig: np.ndarray,
        apple_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        orange_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        prototypes: Optional[Dict[str, ExemplarPrototype]] = None,
        boxes_in_orig_coords: bool = True,
    ) -> PipelineResult:
        """Run the full AETHER pipeline on an arbitrary BGR photograph."""
        t0 = time.perf_counter()
        timing_ms: Dict[str, float] = {}

        # Stage 1: Preprocess
        s = time.perf_counter()
        prep = preprocess_image(bgr_orig, self.cfg)
        timing_ms["preprocess"] = (time.perf_counter() - s) * 1000.0

        # Stage 2: SLIC Superpixels & RAG
        s = time.perf_counter()
        sp_graph = build_superpixel_graph(prep, self.cfg)
        timing_ms["superpixels_rag"] = (time.perf_counter() - s) * 1000.0

        # Stage 6 & 7 (pre-computed): Global Texture Maps + Exemplar Prototypes
        s = time.perf_counter()
        texture_maps = compute_global_texture_maps(prep, self.cfg)
        if prototypes is None:
            if not apple_boxes or not orange_boxes:
                raise ValueError(
                    "Either 'prototypes' or non-empty 'apple_boxes' and 'orange_boxes' must be provided."
                )
            prototypes = build_exemplars_from_boxes(
                prep,
                apple_boxes=apple_boxes,
                orange_boxes=orange_boxes,
                cfg=self.cfg,
                texture_maps=texture_maps,
                boxes_in_orig_coords=boxes_in_orig_coords,
            )
        timing_ms["exemplars"] = (time.perf_counter() - s) * 1000.0

        # Stage 3: Candidate Generation (unsupervised + exemplar saliency)
        s = time.perf_counter()
        raw_candidates = generate_candidates(prep, sp_graph, self.cfg, prototypes=prototypes)
        timing_ms["candidates"] = (time.perf_counter() - s) * 1000.0

        # Stage 4: Touching Fruit Separation (EDT + Watershed)
        s = time.perf_counter()
        clusters = separate_touching_candidates(raw_candidates, prep, self.cfg)
        timing_ms["separation"] = (time.perf_counter() - s) * 1000.0

        # Stage 5: Merge / Split Hypothesis Evaluation
        s = time.perf_counter()
        candidates = evaluate_hypotheses(clusters, prep, self.cfg)
        timing_ms["hypothesis"] = (time.perf_counter() - s) * 1000.0

        # Stage 8: Feature Extraction & Evidence-Driven Classification
        s = time.perf_counter()
        accepted_raw: List[Detection] = []
        uncertain_raw: List[Detection] = []
        orig_h, orig_w = prep.orig_shape

        for idx, cand in enumerate(candidates, start=1):
            feat = extract_features(cand, prep, self.cfg, texture_maps=texture_maps)
            label, conf, evidence = classify_candidate(feat, prototypes, self.cfg)

            x1, y1, x2, y2 = cand.bbox
            orig_bbox = (
                max(0, int(round(x1 * prep.scale_x))),
                max(0, int(round(y1 * prep.scale_y))),
                min(orig_w, int(round(x2 * prep.scale_x))),
                min(orig_h, int(round(y2 * prep.scale_y))),
            )
            orig_centroid = (
                float(cand.centroid[0] * prep.scale_x),
                float(cand.centroid[1] * prep.scale_y),
            )
            orig_area = int(round(cand.area * prep.scale_x * prep.scale_y))

            det = Detection(
                instance_id=idx,
                label=label,
                bbox=orig_bbox,
                centroid=orig_centroid,
                area_px=orig_area,
                confidence=conf,
                evidence=evidence,
                work_mask=cand.mask,
            )
            if label == "unknown":
                uncertain_raw.append(det)
            else:
                accepted_raw.append(det)
        timing_ms["classify"] = (time.perf_counter() - s) * 1000.0

        # Stage 9: Deduplication & Separation Verification
        s = time.perf_counter()
        detections = deduplicate_and_verify(accepted_raw, prep, self.cfg)
        for uid, u in enumerate(uncertain_raw, start=1):
            u.instance_id = uid
        timing_ms["postprocess"] = (time.perf_counter() - s) * 1000.0
        timing_ms["total"] = (time.perf_counter() - t0) * 1000.0

        n_apple = sum(1 for d in detections if d.label == "apple")
        n_orange = sum(1 for d in detections if d.label == "orange")
        counts = {
            "apple": n_apple,
            "orange": n_orange,
            "total_fruits": n_apple + n_orange,
            "uncertain": len(uncertain_raw),
        }

        return PipelineResult(
            detections=detections,
            uncertain=uncertain_raw,
            counts=counts,
            timing_ms=timing_ms,
            image_shape=prep.orig_shape,
        )
