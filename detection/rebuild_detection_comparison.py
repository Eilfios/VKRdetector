from __future__ import annotations

from detection import detection_config as cfg
from detection.detection_utils import load_json, save_csv_rows, save_json
from detection.train_frcnn import finalize_fasterrcnn_from_checkpoint


def rebuild_comparison() -> list[dict]:
    rows = []
    for model_name in cfg.model_names:
        result_path = cfg.get_model_artifact_dir(model_name) / "metrics" / "result.json"
        if not result_path.exists() and model_name == "fasterrcnn_resnet50_fpn":
            finalize_fasterrcnn_from_checkpoint()
        if not result_path.exists():
            raise FileNotFoundError(f"Missing result file: {result_path}")
        row = load_json(result_path)
        row["artifact_dir"] = str(cfg.get_model_artifact_dir(model_name))
        if model_name in {"yolov8s", "yolov8m"}:
            row["checkpoint_path"] = str(cfg.get_model_artifact_dir(model_name) / "checkpoints" / "best.pt")
        elif model_name == "fasterrcnn_resnet50_fpn":
            row["checkpoint_path"] = str(
                cfg.get_model_artifact_dir(model_name) / "checkpoints" / "best_model.pt"
            )
        rows.append(row)

    save_csv_rows(rows, cfg.comparison_csv_path)
    save_json(rows, cfg.comparison_json_path)
    print(f"Saved CSV: {cfg.comparison_csv_path}")
    print(f"Saved JSON: {cfg.comparison_json_path}")
    return rows


def main() -> None:
    rebuild_comparison()


if __name__ == "__main__":
    main()
