from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from detection import detection_config as cfg
from detection.evaluate_detection import evaluate_frcnn
from detection.frcnn_dataset import PokemonDetectionDataset, make_frcnn_dataloader
from detection.detection_utils import save_json


def build_fasterrcnn(num_classes: int):
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def train_one_epoch(model, dataloader, optimizer, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_images = 0
    for images, targets in dataloader:
        images = [image.to(device) for image in images]
        targets = [
            {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in target.items()
            }
            for target in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)
        total_images += len(images)
    return total_loss / max(total_images, 1)


def train_fasterrcnn() -> dict:
    model_name = "fasterrcnn_resnet50_fpn"
    model_config = cfg.model_configs[model_name]
    artifact_dir = cfg.get_model_artifact_dir(model_name)
    checkpoints_dir = artifact_dir / "checkpoints"
    metrics_dir = artifact_dir / "metrics"
    predictions_dir = artifact_dir / "predictions"
    for path in (checkpoints_dir, metrics_dir, predictions_dir):
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_frcnn_dataloader("train", model_config["batch"], shuffle=True)
    val_loader = make_frcnn_dataloader("val", model_config["batch"], shuffle=False)
    test_loader = make_frcnn_dataloader("test", model_config["batch"], shuffle=False)
    class_names = PokemonDetectionDataset("train").class_names
    num_classes = len(class_names) + 1

    model = build_fasterrcnn(num_classes=num_classes).to(device)
    optimizer = SGD(
        model.parameters(),
        lr=model_config["learning_rate"],
        momentum=model_config["momentum"],
        weight_decay=model_config["weight_decay"],
    )
    scheduler = StepLR(
        optimizer,
        step_size=model_config["step_size"],
        gamma=model_config["gamma"],
    )

    best_map50 = -1.0
    best_epoch = 0
    history = {"train_loss": [], "val_mAP50": [], "val_precision": [], "val_recall": []}
    start_time = time.perf_counter()

    for epoch in range(1, model_config["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        val_metrics = evaluate_frcnn(
            model,
            val_loader,
            device,
            class_names,
            score_threshold=model_config["score_threshold"],
            iou_threshold=model_config["iou_threshold"],
        )

        history["train_loss"].append(train_loss)
        history["val_mAP50"].append(val_metrics["mAP50"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])

        print(
            f"{model_name} | Epoch {epoch:03d}/{model_config['epochs']} | "
            f"train_loss={train_loss:.4f} "
            f"val_precision={val_metrics['precision']:.4f} "
            f"val_recall={val_metrics['recall']:.4f} "
            f"val_mAP50={val_metrics['mAP50']:.4f}"
        )

        if val_metrics["mAP50"] > best_map50:
            best_map50 = val_metrics["mAP50"]
            best_epoch = epoch
            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "epoch": epoch,
                    "best_mAP50": best_map50,
                    "image_size": model_config["image_size"],
                },
                checkpoints_dir / "best_model.pt",
            )
            print(f"{model_name} | Saved best checkpoint: mAP50={best_map50:.4f}")

    training_time_sec = time.perf_counter() - start_time
    checkpoint_path = checkpoints_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing Faster R-CNN checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate_frcnn(
        model,
        test_loader,
        device,
        class_names,
        score_threshold=model_config["score_threshold"],
        iou_threshold=model_config["iou_threshold"],
        predictions_dir=predictions_dir,
        max_visualizations=15,
    )

    result = {
        "model_name": model_name,
        "image_size": model_config["image_size"],
        "epochs_completed": model_config["epochs"],
        "best_epoch": best_epoch,
        "training_time_sec": round(training_time_sec, 2),
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "mAP50": test_metrics["mAP50"],
        "mAP50_95": test_metrics["mAP50_95"],
        "num_params": count_parameters(model),
        "notes": "custom IoU evaluator, mAP50 only",
        "artifact_dir": str(artifact_dir),
        "checkpoint_path": str(checkpoint_path),
    }
    save_json(history, metrics_dir / "history.json")
    save_json(result, metrics_dir / "result.json")
    print(result)
    return result


def finalize_fasterrcnn_from_checkpoint(
    epochs_completed: int | None = None,
    training_time_sec: float | None = None,
) -> dict:
    model_name = "fasterrcnn_resnet50_fpn"
    model_config = cfg.model_configs[model_name]
    artifact_dir = cfg.get_model_artifact_dir(model_name)
    checkpoints_dir = artifact_dir / "checkpoints"
    metrics_dir = artifact_dir / "metrics"
    predictions_dir = artifact_dir / "predictions"
    for path in (metrics_dir, predictions_dir):
        path.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoints_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing Faster R-CNN checkpoint: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = make_frcnn_dataloader("test", model_config["batch"], shuffle=False)
    class_names = PokemonDetectionDataset("train").class_names
    num_classes = len(class_names) + 1

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_fasterrcnn(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate_frcnn(
        model,
        test_loader,
        device,
        class_names,
        score_threshold=model_config["score_threshold"],
        iou_threshold=model_config["iou_threshold"],
        predictions_dir=predictions_dir,
        max_visualizations=15,
    )

    result = {
        "model_name": model_name,
        "image_size": model_config["image_size"],
        "epochs_completed": epochs_completed or checkpoint.get("epoch", model_config["epochs"]),
        "best_epoch": checkpoint.get("epoch"),
        "training_time_sec": training_time_sec,
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "mAP50": test_metrics["mAP50"],
        "mAP50_95": test_metrics["mAP50_95"],
        "num_params": count_parameters(model),
        "notes": "recovered from best checkpoint; custom IoU evaluator, mAP50 only",
        "artifact_dir": str(artifact_dir),
        "checkpoint_path": str(checkpoint_path),
    }
    save_json(result, metrics_dir / "result.json")
    print(result)
    return result


def main() -> None:
    train_fasterrcnn()


if __name__ == "__main__":
    main()
