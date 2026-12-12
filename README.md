# AETHER — Adaptive Evidence-driven Topological Hypothesis and Entity Recognition

Classical computer vision system for detecting, separating, and classifying individual apples and oranges in a photograph using user-selected exemplars.

**Strict Classical CV Guarantee**: No YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, CLIP, VLMs, pretrained weights, pretrained embeddings, cloud image APIs, or trained object detectors are used anywhere in this repository.

## Practical Implementation (Real-World Demonstration)

Tested on a real tabletop photograph (`guardex_task2_input.png`, `1024x576`) containing **5 apples** (4 red/pinkish + 1 green) and **4 oranges** across a ceramic bowl and warm wooden table, with touching fruit clusters and background clutter (cloth napkin, glass, wood grain):

| Input Photograph | AETHER Annotated Output |
| :---: | :---: |
| ![Input Photograph](guardex_task2_input.png) | ![AETHER Annotated Output](outputs/guardex_task2_input_annotated.png) |

- **Detected Counts**: `Apples: 5 | Oranges: 4 | Total Fruits: 9 | Uncertain: 3` (Precision `1.000`, Recall `1.000`, F1 `1.000`, Mean IoU `0.870`)
- **CPU Runtime**: `1166–1782 ms` on CPU
- **Full Benchmark & Ablations**: See [Testing_and_Results.md](Testing_and_Results.md)

## Project Structure

- `main.py` — CLI entrypoint supporting interactive exemplar selection, JSON exemplar boxes, or standalone reference crops.
- `aether/`
  - `config.py` — Tunable thresholds, evidence weights, and rendering parameters.
  - `types.py` — Typed dataclasses for pipeline stages and outputs.
  - `preprocess.py` — Aspect-preserving resize, Shades-of-Gray white balance, Lab `L*` CLAHE, bilateral denoising, Scharr gradient magnitude.
  - `superpixels.py` — SLIC superpixels in Lab space and boundary/colour-weighted Region Adjacency Graph (RAG).
  - `candidates.py` — Foreground saliency (Lab chroma, HSV saturation, border background Lab distance, edge energy), superpixel pooling, Otsu thresholding, and morphology.
  - `separation.py` — Euclidean distance transform peak detection and gradient-weighted marker-controlled watershed.
  - `hypothesis.py` — Merge vs. split hypothesis evaluation using seam gradient strength, circularity/solidity gain, appearance difference, and scale consistency.
  - `features.py` — Highlight-filtered Lab quantiles, 2D Hue-Saturation histogram, multi-scale uniform LBP, orientation gradient histogram (HOG), circularity, solidity, and eccentricity.
  - `exemplars.py` — Interactive OpenCV ROI selector, JSON loader/saver, and reference crop prototype builder.
  - `classifier.py` — Transparent multi-evidence scoring (uncalibrated heuristic score in `[0, 1]`) and `unknown` rejection.
  - `postprocess.py` — Mask-IoU/containment deduplication and disjoint instance verification.
  - `visualize.py` — Annotated image rendering and JSON/CSV export.
  - `pipeline.py` — End-to-end orchestrator.
- `tests/` — Automated `pytest` suite and procedural synthetic scene generator.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Execution

### 1. Interactive Exemplar Selection (Recommended for New Photographs)
Draw one or more bounding boxes around an apple (`ENTER`/`SPACE` to add, `ESC`/`Q` when finished), then around an orange:
```powershell
.venv\Scripts\python.exe main.py path\to\photograph.jpg --save-exemplars exemplars.json --output-dir outputs
```

### 2. Reproducible Run with Saved Exemplar JSON
```powershell
.venv\Scripts\python.exe main.py path\to\photograph.jpg --exemplars exemplars.json --output-dir outputs
```

### 3. Using Standalone Reference Crop Images
```powershell
.venv\Scripts\python.exe main.py path\to\photograph.jpg --apple-crops apple1.jpg --orange-crops orange1.jpg --output-dir outputs
```

### Outputs
For an input `<stem>.<ext>`, AETHER preserves the original image untouched and writes to `--output-dir`:
- `<stem>_annotated.png` — Bounding boxes, instance IDs, labels, heuristic evidence scores, uncertain candidates, and summary count banner.
- `<stem>_results.json` — Per-instance coordinates, counts, stage timings, and full evidence breakdowns.
- `<stem>_results.csv` — Tabular detection and rejection summary.

## Running Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```
