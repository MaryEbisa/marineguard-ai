# MarineGuard AI

An end-to-end underwater marine debris detection, ecological triage scoring, and evidence-grounded decision-support pipeline built for final-year B.Tech engineering evaluation.

## Architecture Overview

1. Module 1 - Underwater Object Detection (YOLOv8n)
   - Trained on the 29-class SeaClear marine debris dataset (20 epochs, imgsz=640, release v0.1-m1-yolov8n).
   - Detects debris categories (net_plastic, rope_plastic, rope_fiber, bottle_plastic, etc.) and outputs bounding boxes and confidence scores.
2. Module 2 - Scene Feature Engineering and Priority Scoring (XGBoost v2)
   - src/feature_extractor.py aggregates raw YOLO detections into 14 scene-level indicators (counts, area ratios, confidence stats, entanglement/plastic counts, and hazard-weighted area).
   - models/priority_model_v2.json predicts a provisional 0-100 triage urgency score (Low: 0-30, Medium: 31-60, High: 61-100).
   - src/priority_predictor.py unifies detection, feature extraction, and priority inference inside MarineGuardPriorityPredictor.
3. Module 3 - Evidence-Grounded Ecological Advisor (LLM + RAG) [Next]
   - Retrieves relevant guidance from marine debris references (IUCN, IMO MARPOL Annex V, NOAA) using detected classes and scene priority outputs.
4. Module 4 - Interactive Decision-Support Dashboard (Streamlit + SQLite) [Planned]
   - Displays annotated underwater imagery, priority triage cards, historical logs, and cited ecological guidance.

## Verified Benchmark Results

### Module 1: YOLOv8n (v0.1-m1-yolov8n)
- Held-out SeaClear Test Split (773 images): mAP50 = 0.5648, mAP50-95 = 0.4130, inference ~4.1 ms/image.
- 231-Image Paired Diagnostic Audit (conf=0.25): 1,059 ground-truth boxes vs. 540 predicted boxes (71.4% under-predicted; rope_fiber over-predicted 166 vs. 84 ground-truth).

### Module 2: Scene Priority Scorer (priority_model_v2.json)
- Target Definition: Rule-derived 0-100 proxy urgency rubric from ground-truth annotations (entanglement risk, hazard-weighted coverage, object accumulation, and material persistence). Note: This is a transparent proxy triage target rather than field-measured ecological ground truth.
- Split (n = 231 paired scenes): 149 train / 35 validation / 47 held-out test (X extracted strictly from live YOLOv8n predictions).
- Mean Baseline: MAE = 19.83, RMSE = 22.13, R2 = -0.0025
- Ridge (adj): MAE = 16.13, RMSE = 19.43, R2 = 0.2276
- Random Forest (adj): MAE = 15.89, RMSE = 20.21, R2 = 0.1640
- XGBoost v2 (adj + mono): MAE = 16.13, RMSE = 19.74, R2 = 0.2028

## Repository Structure

- data/priority_labels_231.csv
- data/scene_features_231.csv
- models/feature_columns_v2.json
- models/priority_model_v2.json
- reports/model_evaluation/module2_eval_summary.json
- src/feature_extractor.py
- src/priority_predictor.py
- .gitignore

## Quickstart

```python
from src.priority_predictor import MarineGuardPriorityPredictor

predictor = MarineGuardPriorityPredictor(
    yolo_weights_path="path/to/best.pt",
    xgb_model_path="models/priority_model_v2.json",
    feature_columns_path="models/feature_columns_v2.json",
)

result = predictor.predict_image("sample_underwater.jpg")
print(result["priority_score"], result["priority_band"])
print(result["detections"])
```
