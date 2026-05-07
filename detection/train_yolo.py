from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from detection import detection_config as cfg
from detection.detection_utils import save_json

_ultralytics_config_dir = cfg.artifacts_root / "ultralytics_config"
_ultralytics_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ultralytics_config_dir))
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(_ultralytics_config_dir))

from ultralytics import YOLO


def _metric_or_none(metrics, *names):
    current = metrics
    for name in names:
        current = getattr(current, name, None)
        if current is None:
            return None
    try:
        return float(current)
    except TypeError:
        return current


def train_yolo_model(model_name: str) -> dict:
    if model_name not in {"yolov8s", "yolov8m"}:
        raise ValueError("YOLO model_name must be 'yolov8s' or 'yolov8m'")

    model_config = cfg.model_configs[model_name]
    artifact_dir = cfg.get_model_artifact_dir(model_name)
    checkpoints_dir = artifact_dir / "checkpoints"
    metrics_dir = artifact_dir / "metrics"
    predictions_dir = artifact_dir / "predictions"
    for path in (checkpoints_dir, metrics_dir, predictions_dir):
        path.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_config["weights"])
    start_time = time.perf_counter()
    train_result = model.train(
        data=str(cfg.yolo_data_yaml_path),
        imgsz=model_config["image_size"],
        epochs=model_config["epochs"],
        batch=model_config["batch"],
        patience=model_config["patience"],
        project=str(cfg.artifacts_root),
        name=model_name,
        exist_ok=True,
        device=0 if __import__("torch").cuda.is_available() else "cpu",
    )
    training_time_sec = time.perf_counter() - start_time

    run_dir = Path(getattr(train_result, "save_dir", cfg.artifacts_root / model_name))
    best_source = run_dir / "weights" / "best.pt"
    best_target = checkpoints_dir / "best.pt"
    if best_source.exists():
        shutil.copy2(best_source, best_target)

    trained_model = YOLO(str(best_target if best_target.exists() else model_config["weights"]))
    test_metrics = trained_model.val(
        data=str(cfg.yolo_data_yaml_path),
        split="test",
        imgsz=model_config["image_size"],
        batch=model_config["batch"],
        project=str(artifact_dir),
        name="test_eval",
        exist_ok=True,
    )

    test_images = sorted((cfg.yolo_root / "images" / "test").glob("*.jpg"))[:15]
    if test_images:
        trained_model.predict(
            source=[str(path) for path in test_images],
            imgsz=model_config["image_size"],
            conf=0.25,
            save=True,
            project=str(artifact_dir),
            name="predictions",
            exist_ok=True,
        )

    metrics = {
        "model_name": model_name,
        "image_size": model_config["image_size"],
        "epochs_completed": model_config["epochs"],
        "training_time_sec": round(training_time_sec, 2),
        "precision": _metric_or_none(test_metrics, "box", "mp"),
        "recall": _metric_or_none(test_metrics, "box", "mr"),
        "mAP50": _metric_or_none(test_metrics, "box", "map50"),
        "mAP50_95": _metric_or_none(test_metrics, "box", "map"),
        "num_params": None,
        "notes": "ultralytics YOLO metrics on rebuilt test split",
        "artifact_dir": str(artifact_dir),
        "checkpoint_path": str(best_target),
    }
    save_json(metrics, metrics_dir / "result.json")
    print(metrics)
    return metrics


def main() -> None:
    train_yolo_model("yolov8s")


if __name__ == "__main__":
    main()
