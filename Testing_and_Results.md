# Testing and Results

## Environment
- OS: Windows
- Python: `3.14.10`
- Hardware: CPU only
- Dependencies: `numpy`, `opencv-python`, `scipy`, `scikit-image`, `pytest` (no neural networks, pretrained weights, or cloud APIs)

---

## 1. Real Guardex Task 2 Photograph Evaluation (`guardex_task2_input.jpg`)
- **Input**: `guardex_task2_input.jpg` (`1024x768`), a real phone photograph containing **5 apples** and **5 oranges** on a floral patterned tablecloth alongside non-fruit background objects (steel glass, laptop corner, maroon cloth).
- **Ground Truth & Exemplars**: Manually verified 10-box ground truth in `outputs/guardex_gt.json` and 2 exemplar boxes (1 apple, 1 orange) in `outputs/guardex_exemplars.json`.
- **Outputs**:
  - `outputs/guardex_task2_input_annotated.png`
  - `outputs/guardex_task2_input_results.json`
  - `outputs/guardex_task2_input_results.csv`

### Practical Implementation Visualisation
| Original Input (`guardex_task2_input.jpg`) | AETHER Annotated Output (`outputs/guardex_task2_input_annotated.png`) |
| :---: | :---: |
| ![Input Photograph](guardex_task2_input.jpg) | ![AETHER Annotated Output](outputs/guardex_task2_input_annotated.png) |

### Measured Detection & Classification Results (IoU ≥ 0.40)
| Method | Predicted | TP | Precision | Recall | F1 | Class Acc | Mean BBox IoU | CPU Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full AETHER** | **10** | **10** | **1.000** | **1.000** | **1.000** | **1.000** | **0.840** | **3040.2** |
| Classical Baseline (HSV + Contours) | 23 | 8 | 0.348 | 0.800 | 0.485 | 1.000 | 0.734 | 38.1 |
| Ablation: No Exemplar Saliency | 9 | 9 | 1.000 | 0.900 | 0.947 | 1.000 | 0.769 | 2817.4 |
| Ablation: No Watershed Separation | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 287.7 |
| Ablation: Colour-Only (No Shape/Texture/Size) | 10 | 10 | 1.000 | 1.000 | 1.000 | 1.000 | 0.840 | 3338.4 |

- **Counts (Full AETHER)**: `Apples: 5 | Oranges: 5 | Total Fruits: 10 | Uncertain: 0` (exact match to ground truth; zero background false positives on steel glass, laptop, maroon cloth, or floral pattern).
- **Ablation Findings**:
  - Simple HSV thresholding + contours produced 15 false positives (`Precision = 0.348`), firing heavily on the maroon cloth and patterned tablecloth.
  - Removing exemplar saliency missed 1 fruit and lowered mean bounding-box IoU from `0.840` to `0.769`.
  - Removing watershed separation caused touching/nearby fruits to merge into a single non-circular cluster blob (`F1 = 0.000`).

---

## 2. Automated Test Suite (`pytest -v`)
Command:
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Observed result: **7 passed in 13.46s**.

| Test | Scope | Verified Behaviour |
| :--- | :--- | :--- |
| `test_preprocess_warm_cast_normalisation` | Stage 1 | Shades-of-Gray white balance reduces warm colour cast; Lab & normalised gradient maps valid |
| `test_preprocess_resize_preserves_scale` | Stage 1 | Long edge clamped to `max_long_edge` with accurate `scale_x` / `scale_y` recovery |
| `test_touching_fruits_are_separated_without_oversplitting_singles` | Stages 2–5 | 8-fruit synthetic scene resolved within ±1 of GT |
| `test_classifier_distinguishes_apples_oranges_and_rejects_distractor` | Stages 6–8 | 100% classification on 8 fruits and `unknown` rejection of rectangular distractor |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario0]` | Full pipeline | 5 apples, 4 oranges, touching pair, cast shadows (`precision >= 0.85`, `recall >= 0.85`, `cls_acc >= 0.88`, `< 5s`) |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario1]` | Full pipeline | 4 apples, 5 oranges, touching pair, shadows, warm tungsten lighting cast |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario2]` | Full pipeline | 5 green apples, 5 oranges, rectangular distractor |

---

## 3. Known Limitations
1. **Heavy Occlusion (>50% hidden)**: Distance-transform peaks require a visible interior core; heavily occluded fruits may merge with the occluding fruit or fall below `min_fragment_scale_ratio`.
2. **Multi-Cultivar Exemplar Coverage**: When apples span distinct colours (e.g., red and green in the same photo), selecting at least one exemplar per cultivar colour ensures all variants are represented.
3. **Background Colour Collision**: Saturated backgrounds matching fruit hue/chroma can trigger raw candidates, relying on shape/size/margin rejection to filter them into `unknown`.
4. **Uncalibrated Evidence Scores**: Reported `evidence_score` values are weighted heuristic similarity scores in `[0, 1]`, not calibrated statistical probabilities.
