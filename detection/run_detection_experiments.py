from __future__ import annotations

import torch

from detection import detection_config as cfg
from detection.detection_utils import load_json, print_summary, save_csv_rows, save_json
from detection.prepare_dataset import prepare_dataset
from detection.train_frcnn import train_fasterrcnn
from detection.train_yolo import train_yolo_model


def ensure_prepared_dataset() -> None:
    if not cfg.yolo_data_yaml_path.exists() or not cfg.annotations_path.exists():
        print("Prepared detection dataset not found. Preparing it now.")
        prepare_dataset()
        return

    summary = load_json(cfg.summary_path)
    print("Prepared detection dataset found.")
    print_summary(summary)


def print_comparison_table(rows: list[dict]) -> None:
    columns = [
        "model_name",
        "image_size",
        "epochs_completed",
        "training_time_sec",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "num_params",
        "notes",
    ]
    widths = {
        column: max(len(column), *(len(str(row.get(column))) for row in rows))
        for column in columns
    }
    print(" | ".join(column.ljust(widths[column]) for column in columns))
    print("-+-".join("-" * widths[column] for column in columns))
    for row in rows:
        print(" | ".join(str(row.get(column)).ljust(widths[column]) for column in columns))


def run_detection_experiments() -> list[dict]:
    cfg.artifacts_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    ensure_prepared_dataset()

    results = []
    for model_name in cfg.model_names:
        print("=" * 90)
        print(f"Running detection model: {model_name}")
        if model_name in {"yolov8s", "yolov8m"}:
            results.append(train_yolo_model(model_name))
        elif model_name == "fasterrcnn_resnet50_fpn":
            results.append(train_fasterrcnn())
        else:
            raise ValueError(f"Unknown detection model: {model_name}")

    save_csv_rows(results, cfg.comparison_csv_path)
    save_json(results, cfg.comparison_json_path)

    print("=" * 90)
    print("Detection comparison")
    print_comparison_table(results)
    print(f"Saved CSV: {cfg.comparison_csv_path}")
    print(f"Saved JSON: {cfg.comparison_json_path}")
    return results


def main() -> None:
    run_detection_experiments()


if __name__ == "__main__":
    main()
