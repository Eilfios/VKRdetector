from __future__ import annotations

from pathlib import Path


project_dir = Path(__file__).resolve().parents[1]

dataset_name = "luke-uxl4o/pokemon-clb9k"
detection_single_class = True
single_class_name = "pokemon"
random_seed = 42

train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15

image_size = 640
num_workers = 0

detection_root = project_dir / "data" / "detection"
local_yolo_source_dir = detection_root / "raw" / "pokemon-clb9k"
prepared_root = detection_root / "pokemon_clb9k_prepared"
yolo_root = prepared_root / "yolo"
frcnn_root = prepared_root / "frcnn"
annotations_path = prepared_root / "annotations.json"
summary_path = prepared_root / "summary.json"
yolo_data_yaml_path = yolo_root / "data.yaml"

artifacts_root = project_dir / "artifacts" / "detection"
comparison_csv_path = artifacts_root / "comparison_detection_results.csv"
comparison_json_path = artifacts_root / "comparison_detection_results.json"

model_names = [
    "yolov8s",
    "yolov8m",
    "fasterrcnn_resnet50_fpn",
]

model_configs = {
    "yolov8s": {
        "image_size": 640,
        "epochs": 50,
        "batch": 16,
        "patience": 10,
        "weights": "yolov8s.pt",
    },
    "yolov8m": {
        "image_size": 640,
        "epochs": 50,
        "batch": 8,
        "patience": 10,
        "weights": "yolov8m.pt",
    },
    "fasterrcnn_resnet50_fpn": {
        "image_size": 640,
        "epochs": 25,
        "batch": 2,
        "learning_rate": 0.005,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "step_size": 8,
        "gamma": 0.1,
        "score_threshold": 0.25,
        "iou_threshold": 0.5,
    },
}


def get_model_artifact_dir(model_name: str) -> Path:
    return artifacts_root / model_name


def get_class_names() -> list[str]:
    if detection_single_class:
        return [single_class_name]
    return []
