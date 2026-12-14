"""End-to-end scene priority inference combining YOLOv8n and XGBoost."""

import json
from pathlib import Path
from typing import Any, Dict, Union
import numpy as np
import pandas as pd
from ultralytics import YOLO
from xgboost import XGBRegressor

from feature_extractor import extract_single_scene_features


class MarineGuardPriorityPredictor:
    """Runs YOLOv8n detection -> scene feature extraction -> XGBoost priority scoring."""

    def __init__(
        self,
        yolo_weights_path: Union[str, Path],
        xgb_model_path: Union[str, Path],
        feature_columns_path: Union[str, Path],
        conf_threshold: float = 0.25,
        imgsz: int = 640,
    ) -> None:
        self.yolo_model = YOLO(str(yolo_weights_path))
        self.xgb_model = XGBRegressor()
        self.xgb_model.load_model(str(xgb_model_path))

        with open(feature_columns_path, "r", encoding="utf-8") as f:
            self.feature_columns = json.load(f)

        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

    @staticmethod
    def score_to_band(score: float) -> str:
        """Map 0-100 provisional score to presentation priority bands."""
        if score <= 30.0:
            return "Low"
        if score <= 60.0:
            return "Medium"
        return "High"

    def predict_image(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Run full detection and proxy priority estimation on one underwater image."""
        result = self.yolo_model.predict(
            source=str(image_path),
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )[0]

        raw_features = extract_single_scene_features(result, self.yolo_model.names)

        # Compute v2 adjusted hazard feature if expected by feature_columns
        total_area = max(raw_features["total_area_ratio"], 1e-6)
        ent_share = raw_features["entanglement_area_ratio"] / total_area
        discount = (
            float(np.clip(1.0 - 0.25 * ent_share, 0.75, 1.0))
            if raw_features["entanglement_count"] > 0
            else 1.0
        )
        raw_features["adj_weighted_hazard"] = (
            raw_features["weighted_hazard_score"] * discount
        )

        row_df = pd.DataFrame(
            [{col: raw_features.get(col, 0.0) for col in self.feature_columns}]
        )
        raw_pred = float(self.xgb_model.predict(row_df)[0])
        priority_score = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)

        detections = []
        for box in result.boxes:
            cls_id = int(box.cls[0])
            detections.append(
                {
                    "class_name": self.yolo_model.names.get(cls_id, f"class_{cls_id}"),
                    "confidence": round(float(box.conf[0]), 4),
                    "xyxy": [round(float(v), 2) for v in box.xyxy[0].tolist()],
                }
            )

        return {
            "image_name": Path(image_path).name,
            "priority_score": priority_score,
            "priority_band": self.score_to_band(priority_score),
            "detections": detections,
            "scene_features": raw_features,
        }
