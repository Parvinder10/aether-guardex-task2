# Testing and Results

## Environment
- OS: Windows
- Python: `3.14.10`
- Hardware: CPU only
- Dependencies: `numpy`, `opencv-python`, `scipy`, `scikit-image`, `pytest` (no neural networks, pretrained weights, or cloud APIs)

---

## 1. Real Guardex Task 2 Photograph Evaluation (`guardex_task2_input.jpg`)
- **Input**: `guardex_task2_input.jpg` (`1024x576`), containing **5 apples** (4 red/pinkish + 1 green) and **4 oranges** across a white ceramic bowl and a warm wooden table, with touching fruit clusters plus non-fruit background objects (bowl, cloth napkin, glass, wood grain).
- **Ground Truth & Exemplars**: Manually verified 9-box ground truth in `outputs/guardex_gt.json` and 3 exemplar boxes (1 red apple, 1 green apple, 1 orange) in `outputs/guardex_exemplars.json`.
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
| **Full AETHER** | **9** | **9** | **1.000** | **1.000** | **1.000** | **1.000** | **0.870** | **1166–1782** |
| Classical Baseline (HSV + Contours) | 11 | 3 | 0.273 | 0.333 | 0.300 | 1.000 | 0.745 | 9.5 |
| Ablation: No Exemplar Saliency | 3 | 3 | 1.000 | 0.333 | 0.500 | 1.000 | 0.833 | 1129.9 |
| Ablation: No Watershed Separation | 1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 179.4 |
| Ablation: Colour-Only (No Shape/Texture/Size) | 10 | 8 | 0.800 | 0.889 | 0.842 | 1.000 | 0.868 | 1596.9 |

- **Counts (Full AETHER)**: `Apples: 5 | Oranges: 4 | Total Fruits: 9 | Uncertain: 2` (exact match to ground truth).
- **Honest Uncertainty Handling**: Background cloth/glass (`circ=0.23, sol=0.52`) and a small corner wood patch (`r=23.0 < 25.4`) were rejected as `unknown` rather than forced into fruit classes.
- **Ablation Findings**:
  - Removing exemplar saliency caused global Otsu thresholding to miss fruits on the warm wooden table (`Recall` dropped from `1.000` to `0.333`).
  - Removing watershed separation left touching clusters merged (`F1 = 0.000`).
  - Removing shape, texture, and size evidence allowed background clutter to leak in (`Precision` dropped from `1.000` to `0.800`).

---

## 2. Automated Test Suite (`pytest -v`)
Command:
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Observed result after final code refinements: **7 passed in 13.46s**.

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
2. **Multi-Cultivar Exemplar Coverage**: When apples span distinct colours (e.g., red and green in the same photo), selecting at least one exemplar per cultivar colour (as done here) ensures all variants are represented.
3. **Background Colour Collision**: Warm wood or orange-tinted surfaces can still trigger raw candidates, relying on shape/size/margin rejection to filter them into `unknown`.
4. **Uncalibrated Evidence Scores**: Reported `evidence_score` values are weighted heuristic similarity scores in `[0, 1]`, not calibrated statistical probabilities.
