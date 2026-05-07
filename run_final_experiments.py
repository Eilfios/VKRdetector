from __future__ import annotations

from pathlib import Path

import torch

import config
from dataset import (
    get_dataset_summary,
    get_datasets,
    make_dataloaders,
    print_dataset_summary,
    save_class_mapping,
)
from metrics import (
    build_per_class_accuracy,
    save_confusion_artifacts,
    save_per_class_accuracy,
)
from model import build_model, count_parameters
from training import evaluate_checkpoint, train_model_with_config
from utils import plot_metric_history, save_csv_rows, save_json, set_seed


def prepare_artifact_dirs(model_name: str) -> dict[str, Path]:
    root = config.get_model_artifact_dir(model_name)
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "plots": root / "plots",
        "metrics": root / "metrics",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def print_comparison_table(rows: list[dict]) -> None:
    columns = [
        "model_name",
        "image_size",
        "batch_size",
        "epochs_completed",
        "best_val_acc",
        "test_acc",
        "top3_acc",
        "test_loss",
        "total_params",
        "trainable_params",
        "training_time_sec",
    ]
    widths = {
        column: max(len(column), *(len(str(row[column])) for row in rows))
        for column in columns
    }
    header = " | ".join(column.ljust(widths[column]) for column in columns)
    separator = "-+-".join("-" * widths[column] for column in columns)

    print(header)
    print(separator)
    for row in rows:
        print(" | ".join(str(row[column]).ljust(widths[column]) for column in columns))


def run_final_experiment(model_name: str, device: torch.device) -> dict:
    model_config = config.get_final_model_config(model_name)

    print("=" * 90)
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(
        f"Config: image_size={model_config['image_size']} "
        f"batch_size={model_config['batch_size']} "
        f"normalize={model_config['use_normalize']} "
        f"augmentation={model_config['augmentation_mode']}"
    )

    set_seed(config.random_seed)
    artifact_dirs = prepare_artifact_dirs(model_name)

    train_dataset, val_dataset, test_dataset, class_to_idx, idx_to_class = get_datasets(
        augmentation_mode=model_config["augmentation_mode"],
        image_size=model_config["image_size"],
        use_normalize=model_config["use_normalize"],
    )
    dataset_summary = get_dataset_summary(train_dataset, val_dataset, test_dataset)
    num_classes = len(class_to_idx)

    print(f"Classes: {num_classes}")
    print_dataset_summary(dataset_summary)

    save_json(dataset_summary, artifact_dirs["metrics"] / "dataset_summary.json")
    save_class_mapping(class_to_idx, artifact_dirs["metrics"] / "class_mapping.json")
    save_json(model_config, artifact_dirs["metrics"] / "training_config.json")

    train_loader, val_loader, test_loader = make_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=model_config["batch_size"],
    )

    model = build_model(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=model_config["pretrained"],
        finetune_mode=model_config["finetune_mode"],
    ).to(device)
    total_params, initial_trainable_params = count_parameters(model)
    print(f"Parameters: total={total_params:,} initially_trainable={initial_trainable_params:,}")

    checkpoint_path = artifact_dirs["checkpoints"] / "best_model.pt"
    train_result = train_model_with_config(
        model=model,
        model_name=model_name,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
        checkpoint_path=checkpoint_path,
        train_config=model_config,
    )

    history = train_result["history"]
    save_json(history, artifact_dirs["metrics"] / "history.json")
    plot_metric_history(
        history,
        "train_loss",
        "val_loss",
        "Loss",
        artifact_dirs["plots"] / "loss.png",
    )
    plot_metric_history(
        history,
        "train_acc",
        "val_acc",
        "Accuracy",
        artifact_dirs["plots"] / "accuracy.png",
    )

    test_metrics = evaluate_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
        test_loader=test_loader,
        device=device,
        num_classes=num_classes,
    )
    per_class_rows = build_per_class_accuracy(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        idx_to_class,
    )
    save_per_class_accuracy(per_class_rows, artifact_dirs["metrics"])
    save_confusion_artifacts(
        test_metrics["y_true"],
        test_metrics["y_pred"],
        idx_to_class,
        plots_dir=artifact_dirs["plots"],
        metrics_dir=artifact_dirs["metrics"],
    )

    _, final_trainable_params = count_parameters(model)
    result = {
        "model_name": model_name,
        "image_size": model_config["image_size"],
        "batch_size": model_config["batch_size"],
        "epochs_completed": train_result["epochs_completed"],
        "best_epoch": train_result["best_epoch"],
        "best_val_acc": round(train_result["best_val_acc"], 6),
        "test_acc": round(test_metrics["accuracy"], 6),
        "top3_acc": round(test_metrics["top3_accuracy"], 6),
        "test_loss": round(test_metrics["loss"], 6),
        "total_params": total_params,
        "initial_trainable_params": initial_trainable_params,
        "trainable_params": final_trainable_params,
        "training_time_sec": round(train_result["training_time_sec"], 2),
        "checkpoint_path": str(checkpoint_path),
        "artifact_dir": str(artifact_dirs["root"]),
    }
    save_json(result, artifact_dirs["metrics"] / "result.json")

    print(f"Best val accuracy: {result['best_val_acc']:.4f}")
    print(f"Test loss: {result['test_loss']:.4f}")
    print(f"Test accuracy: {result['test_acc']:.4f}")
    print(f"Top-3 accuracy: {result['top3_acc']:.4f}")
    print(f"Training time: {result['training_time_sec']:.1f}s")
    print(f"Artifacts: {artifact_dirs['root']}")
    return result


def main() -> None:
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("CUDA is not available. Training will run on CPU.")
    else:
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    comparison_rows = []
    for model_name in config.final_model_names:
        comparison_rows.append(run_final_experiment(model_name, device))

    save_csv_rows(comparison_rows, config.comparison_csv_path)
    save_json(comparison_rows, config.comparison_json_path)

    print("=" * 90)
    print("Final candidate comparison")
    print_comparison_table(comparison_rows)
    print(f"Saved comparison CSV: {config.comparison_csv_path}")
    print(f"Saved comparison JSON: {config.comparison_json_path}")


if __name__ == "__main__":
    main()
