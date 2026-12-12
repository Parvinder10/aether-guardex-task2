"""Tests for Stage 6, 7 & 8: feature extraction, exemplar classification, and unknown rejection."""

import numpy as np

from aether.classifier import classify_candidate
from aether.config import AetherConfig
from aether.exemplars import build_exemplars_from_boxes
from aether.features import compute_global_texture_maps, extract_features
from aether.preprocess import preprocess_image
from aether.types import CandidateRegion
from tests.synthetic import generate_fruit_scene


def test_classifier_distinguishes_apples_oranges_and_rejects_distractor():
    cfg = AetherConfig()
    img, gt, ex_boxes = generate_fruit_scene(
        n_apples=4,
        n_oranges=4,
        touching_pairs=False,
        add_distractor=True,
        seed=21,
    )
    prep = preprocess_image(img, cfg)
    tmaps = compute_global_texture_maps(prep, cfg)
    prototypes = build_exemplars_from_boxes(
        prep, ex_boxes["apple"], ex_boxes["orange"], cfg, texture_maps=tmaps
    )

    correct = 0
    fruit_total = 0
    distractor_rejected = False

    for idx, obj in enumerate(gt):
        cand = CandidateRegion(
            cid=idx,
            mask=obj.mask,
            bbox=obj.bbox,
            area=int(obj.mask.sum()),
            centroid=obj.center,
        )
        feat = extract_features(cand, prep, cfg, texture_maps=tmaps)
        label, conf, _ = classify_candidate(feat, prototypes, cfg)
        if obj.label == "distractor":
            distractor_rejected = (label == "unknown")
        else:
            fruit_total += 1
            if label == obj.label:
                correct += 1

    assert distractor_rejected, "Non-fruit distractor should be rejected as 'unknown'"
    assert correct == fruit_total
