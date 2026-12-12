# Task Explanation (Candidate Reference)

*Use this as a structured reference to explain AETHER in your own words.*

## What Problem AETHER Solves
The goal is to take a single photograph containing 4–5 apples and 4–5 oranges and automatically locate, separate, count, and label each fruit using **only classical computer vision**—no deep learning, no pretrained models, and no cloud APIs.

## How the Pipeline Works (Step by Step)
1. **Illumination Normalisation**: Real photos vary in lighting colour and brightness. AETHER resizes the image for fast CPU processing, balances colour casts (Shades-of-Gray), normalises contrast on the lightness channel (`L*` CLAHE), and smooths sensor noise without blurring edges (bilateral filter).
2. **Superpixels & Region Adjacency Graph (RAG)**: Instead of working on raw pixels alone, SLIC groups pixels into compact superpixels that align with object boundaries. A graph connects neighbouring superpixels weighted by colour difference and edge strength.
3. **Candidate Generation**: Fruits usually stand out from the background in colour richness (chroma/saturation) and contrast against the image border. AETHER combines these cues with Otsu thresholding and morphological closing/hole-filling (which repairs white specular glare spots on shiny apples).
4. **Separating Touching Fruits**: When two fruits touch, they form a single connected blob. AETHER computes a Euclidean distance transform (distance to the nearest background pixel) to find each fruit's centre peak, then runs a gradient-weighted watershed to split the blob along the valley between them.
5. **Merge vs. Split Hypothesis Check**: Watershed can sometimes over-split a single fruit. AETHER checks every proposed split by asking: *Is there a real edge along the cut? Do the two halves look more circular/solid apart than together? Are they a reasonable fruit size?* If not, it merges them back.
6. **Describing Each Candidate**: Each region is described by its Lab/HSV colour distribution, uniform Local Binary Patterns (LBP—capturing dimpled orange peel vs. smooth apple skin), gradient orientations (HOG), and shape (circularity, solidity).
7. **User-Selected Exemplars & Transparent Scoring**: The user marks at least one apple and one orange on the image (or provides reference crops). AETHER compares every candidate against these exemplars using explicit weighted scores for colour, texture, shape, and size.
8. **Honest Rejection (`unknown`) & Deduplication**: If a region is misshapen, has weak similarity to both classes, or is too close to call (small margin), AETHER labels it `unknown` instead of forcing a guess. Finally, overlapping masks are suppressed so each fruit is counted once.
