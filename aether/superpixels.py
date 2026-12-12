"""Stage 2: SLIC superpixels and Region Adjacency Graph (RAG) construction."""

from typing import Dict, Tuple
import numpy as np
from skimage.segmentation import slic

from aether.config import AetherConfig
from aether.types import PreprocessedImage, SuperpixelGraph


def build_superpixel_graph(prep: PreprocessedImage, cfg: AetherConfig) -> SuperpixelGraph:
    """Segment image into SLIC superpixels and build a boundary/colour-weighted RAG."""
    labels = slic(
        prep.rgb,
        n_segments=cfg.slic_n_segments,
        compactness=cfg.slic_compactness,
        sigma=cfg.slic_sigma,
        start_label=0,
        convert2lab=True,
    ).astype(np.int32)

    n_segments = int(labels.max()) + 1
    flat_labels = labels.ravel()
    sp_areas = np.bincount(flat_labels, minlength=n_segments).astype(np.int32)

    sp_lab = np.zeros((n_segments, 3), dtype=np.float32)
    denom = np.maximum(sp_areas, 1).astype(np.float32)
    for ch in range(3):
        sp_lab[:, ch] = np.bincount(
            flat_labels, weights=prep.lab[..., ch].ravel(), minlength=n_segments
        ) / denom

    # Vectorised boundary extraction between adjacent pixels with different superpixel IDs
    pairs_list = []
    grad_list = []

    # Horizontal transitions
    h_diff = labels[:, :-1] != labels[:, 1:]
    if np.any(h_diff):
        u_h = labels[:, :-1][h_diff]
        v_h = labels[:, 1:][h_diff]
        g_h = 0.5 * (prep.grad_mag[:, :-1][h_diff] + prep.grad_mag[:, 1:][h_diff])
        pairs_list.append(np.stack([np.minimum(u_h, v_h), np.maximum(u_h, v_h)], axis=1))
        grad_list.append(g_h)

    # Vertical transitions
    v_diff = labels[:-1, :] != labels[1:, :]
    if np.any(v_diff):
        u_v = labels[:-1, :][v_diff]
        v_v = labels[1:, :][v_diff]
        g_v = 0.5 * (prep.grad_mag[:-1, :][v_diff] + prep.grad_mag[1:, :][v_diff])
        pairs_list.append(np.stack([np.minimum(u_v, v_v), np.maximum(u_v, v_v)], axis=1))
        grad_list.append(g_v)

    adjacency: Dict[Tuple[int, int], float] = {}
    if pairs_list:
        all_pairs = np.concatenate(pairs_list, axis=0)
        all_grads = np.concatenate(grad_list, axis=0)

        # Encode (u, v) into 64-bit integer keys for fast grouping
        keys = all_pairs[:, 0].astype(np.int64) * n_segments + all_pairs[:, 1].astype(np.int64)
        uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        sum_grads = np.bincount(inv, weights=all_grads)
        mean_grads = sum_grads / np.maximum(counts, 1)

        u_idx = (uniq_keys // n_segments).astype(np.int32)
        v_idx = (uniq_keys % n_segments).astype(np.int32)

        # Lab Delta E (normalised roughly to [0, 1] by dividing by 50)
        delta_e = np.linalg.norm(sp_lab[u_idx] - sp_lab[v_idx], axis=1) / 50.0
        delta_e = np.clip(delta_e, 0.0, 1.5)

        weights = cfg.rag_color_weight * delta_e + cfg.rag_edge_weight * mean_grads
        for u, v, w in zip(u_idx.tolist(), v_idx.tolist(), weights.tolist()):
            adjacency[(u, v)] = float(w)

    return SuperpixelGraph(
        labels=labels,
        n_segments=n_segments,
        sp_lab=sp_lab,
        sp_areas=sp_areas,
        adjacency=adjacency,
    )
