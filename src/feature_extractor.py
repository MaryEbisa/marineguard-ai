"""Scene-level feature extraction from Ultralytics YOLO detection results."""

import os
from typing import Dict, List, Sequence
import numpy as np
import pandas as pd

ENTANGLEMENT_CLASSES = {"net_plastic", "rope_fiber", "rope_plastic"}

PLASTIC_CLASSES = {
    "bag_plastic",
    "bottle_plastic",
    "container_plastic",
    "cup_plastic",
    "lid_plastic",
    "net_plastic",
    "pipe_plastic",
    "rope_plastic",
    "sanitaries_plastic",
    "snack_wrapper_plastic",
    "tarp_plastic",
}

# Provisional domain-informed hazard weights (0.0 - 1.0) for feature aggregation;
# not a scientifically validated ecological damage scale on its own.
PROVISIONAL_HAZARD_WEIGHTS: Dict[str, float] = {
    "net_plastic": 0.95,
    "rope_plastic": 0.88,
    "rope_fiber": 0.85,
    "bag_plastic": 0.82,
    "snack_wrapper_plastic": 0.78,
    "sanitaries_plastic": 0.76,
    "tire_rubber": 0.75,
    "wreckage_metal": 0.72,
    "cup_plastic": 0.68,
    "bottle_plastic": 0.66,
    "container_plastic": 0.65,
    "container_middle_size_metal": 0.64,
    "lid_plastic": 0.64,
    "pipe_plastic": 0.62,
    "tarp_plastic": 0.62,
    "clothing_fiber": 0.60,
    "bottle_glass": 0.58,
    "jar_glass": 0.56,
    "can_metal": 0.55,
    "cable_metal": 0.55,
    "boot_rubber": 0.52,
    "unknown_instance": 0.50,
    "cup_ceramic": 0.45,
    "furniture_wood": 0.35,
    "cardboard_paper": 0.34,
    "snack_wrapper_paper": 0.32,
    "tube_cement": 0.32,
    "brick_clay": 0.30,
    "branch_wood": 0.22,
}


def extract_single_scene_features(
    result,
    class_names: Dict[int, str],
    high_conf_threshold: float = 0.60,
) -> Dict[str, float]:
    """Convert one Ultralytics Results object into a single scene-level feature row."""
    orig_h, orig_w = result.orig_shape
    img_area = float(orig_h * orig_w)
    if img_area <= 0:
        img_area = 1.0

    areas: List[float] = []
    confs: List[float] = []
    classes: List[str] = []
    conf_weighted_areas: List[float] = []
    hazard_weighted_areas: List[float] = []

    for box in result.boxes:
        cls_id = int(box.cls[0])
        cls_name = class_names.get(cls_id, f"class_{cls_id}")
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        w_box = max(0.0, x2 - x1)
        h_box = max(0.0, y2 - y1)
        area_ratio = (w_box * h_box) / img_area

        hz = PROVISIONAL_HAZARD_WEIGHTS.get(cls_name, 0.50)

        areas.append(area_ratio)
        confs.append(conf)
        classes.append(cls_name)
        conf_weighted_areas.append(area_ratio * conf)
        hazard_weighted_areas.append(area_ratio * conf * hz)

    n_det = len(classes)
    if n_det == 0:
        return {
            "num_detections": 0,
            "unique_classes": 0,
            "total_area_ratio": 0.0,
            "mean_area_ratio": 0.0,
            "max_area_ratio": 0.0,
            "mean_conf": 0.0,
            "min_conf": 0.0,
            "high_conf_count": 0,
            "entanglement_count": 0,
            "entanglement_area_ratio": 0.0,
            "plastic_count": 0,
            "unknown_instance_count": 0,
            "conf_weighted_area": 0.0,
            "weighted_hazard_score": 0.0,
        }

    areas_arr = np.asarray(areas, dtype=np.float64)
    confs_arr = np.asarray(confs, dtype=np.float64)

    ent_mask = np.asarray([c in ENTANGLEMENT_CLASSES for c in classes], dtype=bool)
    pla_mask = np.asarray([c in PLASTIC_CLASSES for c in classes], dtype=bool)
    unk_count = sum(1 for c in classes if c == "unknown_instance")
    high_conf_cnt = int(np.sum(confs_arr >= high_conf_threshold))

    return {
        "num_detections": int(n_det),
        "unique_classes": int(len(set(classes))),
        "total_area_ratio": float(np.sum(areas_arr)),
        "mean_area_ratio": float(np.mean(areas_arr)),
        "max_area_ratio": float(np.max(areas_arr)),
        "mean_conf": float(np.mean(confs_arr)),
        "min_conf": float(np.min(confs_arr)),
        "high_conf_count": high_conf_cnt,
        "entanglement_count": int(np.sum(ent_mask)),
        "entanglement_area_ratio": float(np.sum(areas_arr[ent_mask])),
        "plastic_count": int(np.sum(pla_mask)),
        "unknown_instance_count": int(unk_count),
        "conf_weighted_area": float(np.sum(conf_weighted_areas)),
        "weighted_hazard_score": float(np.sum(hazard_weighted_areas)),
    }


def build_scene_features_df(
    image_paths: Sequence[str],
    results: Sequence,
    class_names: Dict[int, str],
) -> pd.DataFrame:
    """Build a scene-level DataFrame aligned with image_paths and YOLO results."""
    rows = []
    for img_path, res in zip(image_paths, results):
        row = {"image_name": os.path.basename(img_path), "image_path": img_path}
        row.update(extract_single_scene_features(res, class_names))
        rows.append(row)
    return pd.DataFrame(rows)
