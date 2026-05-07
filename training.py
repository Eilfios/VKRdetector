from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

import config
from metrics import evaluate_model
from model import apply_finetune_mode
from utils import EarlyStopping


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            if logits.ndim != 2 or logits.size(1) != num_classes:
                raise ValueError(
                    f"Model output dimension mismatch: expected {num_classes} classes, "
                    f"got logits shape {tuple(logits.shape)}"
                )

            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    checkpoint_path: str | Path,
) -> dict:
    train_config = {
        "label_smoothing": 0.0,
        "weight_decay": config.weight_decay,
        "image_size": config.image_size,
        "use_normalize": config.use_normalize,
        "augmentation_mode": config.augmentation_mode,
        "stages": [
            {
                "name": "train",
                "epochs": config.num_epochs,
                "learning_rate": config.learning_rate,
                "trainable_mode": config.pretrained_finetune_mode,
                "scheduler": "plateau",
                "early_stopping_patience": config.early_stopping_patience,
            }
        ],
    }
    return train_model_with_config(
        model=model,
        model_name=model_name,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
        checkpoint_path=checkpoint_path,
        train_config=train_config,
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    epochs: int,
):
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    if scheduler_name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.lr_scheduler_factor,
            patience=config.lr_scheduler_patience,
        )
    raise ValueError("scheduler must be 'cosine' or 'plateau'")


def _step_scheduler(scheduler, scheduler_name: str, val_acc: float) -> None:
    if scheduler_name == "plateau":
        scheduler.step(val_acc)
    else:
        scheduler.step()


def _trainable_parameters(model: nn.Module):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def train_model_with_config(
    model: nn.Module,
    model_name: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    checkpoint_path: str | Path,
    train_config: dict,
) -> dict:
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(train_config.get("label_smoothing", 0.0)),
    )
    history = {
        "stage": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_acc = None
    best_epoch = 0
    completed_epochs = 0
    start_time = time.perf_counter()

    for stage in train_config["stages"]:
        stage_name = stage["name"]
        stage_epochs = int(stage["epochs"])
        learning_rate = float(stage["learning_rate"])
        trainable_mode = stage.get("trainable_mode", "finetune")
        scheduler_name = stage.get("scheduler", "cosine")
        patience = int(stage.get("early_stopping_patience", config.early_stopping_patience))

        apply_finetune_mode(model, model_name, trainable_mode)
        trainable_parameters = _trainable_parameters(model)
        if not trainable_parameters:
            raise RuntimeError(f"{model_name} stage {stage_name}: no trainable parameters")

        optimizer = AdamW(
            trainable_parameters,
            lr=learning_rate,
            weight_decay=float(train_config.get("weight_decay", config.weight_decay)),
        )
        scheduler = _build_scheduler(optimizer, scheduler_name, stage_epochs)
        early_stopping = EarlyStopping(patience=patience, mode="max")

        print(
            f"{model_name} | Stage '{stage_name}' | epochs={stage_epochs} "
            f"lr={learning_rate:.6f} mode={trainable_mode}"
        )

        for stage_epoch in range(1, stage_epochs + 1):
            completed_epochs += 1
            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                num_classes,
                optimizer=optimizer,
            )
            val_loss, val_acc = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                num_classes,
            )

            _step_scheduler(scheduler, scheduler_name, val_acc)
            current_lr = optimizer.param_groups[0]["lr"]

            history["stage"].append(stage_name)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            history["lr"].append(current_lr)

            print(
                f"{model_name} | {stage_name} "
                f"Epoch {stage_epoch:03d}/{stage_epochs} "
                f"(global {completed_epochs:03d}) | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
                f"lr={current_lr:.6f}"
            )

            if best_val_acc is None or val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = completed_epochs
                torch.save(
                    {
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "num_classes": num_classes,
                        "best_val_acc": best_val_acc,
                        "epoch": completed_epochs,
                        "stage": stage_name,
                        "image_size": train_config.get("image_size", config.image_size),
                        "use_normalize": train_config.get("use_normalize", config.use_normalize),
                        "augmentation_mode": train_config.get(
                            "augmentation_mode",
                            config.augmentation_mode,
                        ),
                        "finetune_mode": trainable_mode,
                        "label_smoothing": train_config.get("label_smoothing", 0.0),
                    },
                    checkpoint_path,
                )
                print(f"{model_name} | Saved best checkpoint: val_acc={best_val_acc:.4f}")

            if early_stopping.step(val_acc):
                print(f"{model_name} | Stage '{stage_name}' early stopping triggered.")
                break

    training_time_sec = time.perf_counter() - start_time
    if best_val_acc is None:
        raise RuntimeError(f"{model_name}: training finished without completed epochs")

    apply_finetune_mode(model, model_name, "finetune")
    return {
        "history": history,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "epochs_completed": completed_epochs,
        "training_time_sec": training_time_sec,
        "checkpoint_path": str(checkpoint_path),
    }


def load_checkpoint_or_fail(path: str | Path, device: torch.device) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device)


def evaluate_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict:
    checkpoint = load_checkpoint_or_fail(checkpoint_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    criterion = nn.CrossEntropyLoss()
    return evaluate_model(model, test_loader, criterion, device, num_classes)
