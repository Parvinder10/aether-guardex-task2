# Testing and Results

## Environment
- OS: Windows
- Python: `3.14.10`
- Hardware: CPU only
- Dependencies: `numpy`, `opencv-python`, `scipy`, `scikit-image`, `pytest` (no neural networks, pretrained weights, or cloud APIs)

## Real-Photograph Status
No external Guardex Task 2 photograph was present in the workspace (`d:\task2 parv`) during this run. In accordance with strict non-fabrication rules, **no real-photograph metrics or ground-truth annotations are reported or fabricated here**. All observed results below come directly from the automated `pytest` suite and the CLI smoke run on the procedural synthetic scene (`outputs/demo_input.png`).

## Automated Test Suite (`pytest -v`)
Command:
```powershell
.venv\Scripts\python.exe -m pytest -v
```
Observed result: **7 passed in 15.39s**.

| Test | Scope | Verified Behaviour |
| :--- | :--- | :--- |
| `test_preprocess_warm_cast_normalisation` | Stage 1 | Shades-of-Gray white balance reduces warm colour cast; Lab & normalised gradient maps valid |
| `test_preprocess_resize_preserves_scale` | Stage 1 | Long edge clamped to `max_long_edge` with accurate `scale_x` / `scale_y` recovery |
| `test_touching_fruits_are_separated_without_oversplitting_singles` | Stages 2–5 | 8-fruit scene (4 apples, 4 oranges, touching pair, shadows, highlights) resolved within ±1 of GT |
| `test_classifier_distinguishes_apples_oranges_and_rejects_distractor` | Stages 6–8 | 100% classification on 8 fruits and `unknown` rejection of rectangular distractor |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario0]` | Full pipeline | 5 apples, 4 oranges, touching pair, cast shadows (`precision >= 0.85`, `recall >= 0.85`, `cls_acc >= 0.88`, `< 5s`) |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario1]` | Full pipeline | 4 apples, 5 oranges, touching pair, shadows, warm tungsten lighting cast |
| `test_end_to_end_pipeline_accuracy_and_latency[scenario2]` | Full pipeline | 5 green apples, 5 oranges, rectangular distractor |

## CLI End-to-End Smoke Run (`outputs/demo_input.png`)
Command:
```powershell
.venv\Scripts\python.exe main.py outputs/demo_input.png --exemplars outputs/demo_exemplars.json --output-dir outputs
```
Observed output:
- Input image: `800x600` (`5` apples, `4` oranges, `1` touching pair, `1` non-fruit distractor)
- Detected counts: **Apples: 5 | Oranges: 4 | Total Fruits: 9 | Uncertain: 1**
- Distractor handling: Rejected as `unknown` (`evidence=0.238`, `reason=rejected_low_evidence(best=0.24<0.44)`)
- Total CPU runtime: **881.0 ms**
- Exported files: `outputs/demo_input_annotated.png`, `outputs/demo_input_results.json`, `outputs/demo_input_results.csv`

## Known Limitations
1. **Heavy Occlusion (>50% hidden)**: Distance-transform peaks require a visible interior core; heavily occluded fruits may merge with the occluding fruit or fall below `min_fragment_scale_ratio`.
2. **Extreme Specular Glare or Dark Shadows**: While morphological hole-filling and highlight-masked Lab quantiles mitigate moderate glare and shadows, severe connected shadows with warm-tinted surfaces can distort bounding boxes.
3. **Background Colour Collision**: If the background shares both high chroma and similar hue to an apple or orange (e.g., bright red/orange tablecloth), border-based background estimation may under-segment or leak background superpixels.
4. **Uncalibrated Evidence Scores**: Reported `evidence_score` values are weighted heuristic similarity scores in `[0, 1]`, not calibrated statistical probabilities.
5. **Real Photograph Validation Pending**: Evaluation on the actual Guardex Task 2 photograph, manual ground-truth IoU, and real-image ablation runs remain to be executed once the photograph is supplied.
