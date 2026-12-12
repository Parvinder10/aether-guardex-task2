"""Tests for Stage 4 & 5: touching fruit separation and merge/split hypothesis evaluation."""

from aether.candidates import generate_candidates
from aether.config import AetherConfig
from aether.hypothesis import evaluate_hypotheses
from aether.preprocess import preprocess_image
from aether.separation import separate_touching_candidates
from aether.superpixels import build_superpixel_graph
from tests.synthetic import generate_fruit_scene


def test_touching_fruits_are_separated_without_oversplitting_singles():
    cfg = AetherConfig()
    img, gt, _ = generate_fruit_scene(
        n_apples=4,
        n_oranges=4,
        touching_pairs=True,
        add_shadows=True,
        add_highlights=True,
        seed=7,
    )
    prep = preprocess_image(img, cfg)
    sp_graph = build_superpixel_graph(prep, cfg)
    blobs = generate_candidates(prep, sp_graph, cfg)
    clusters = separate_touching_candidates(blobs, prep, cfg)
    resolved = evaluate_hypotheses(clusters, prep, cfg)

    # Total GT fruits = 8; resolved count should be exact or within +/-1
    assert abs(len(resolved) - len(gt)) <= 1
    assert len(resolved) >= 7
