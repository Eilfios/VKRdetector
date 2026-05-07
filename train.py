from __future__ import annotations

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config
from dataset import get_dataloaders
from model import build_model
from utils import EarlyStopping, accuracy_from_logits, plot_history, save_json, set_seed


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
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
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def main() -> None:
    set_seed(config.random_seed)
    config.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    config.plots_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, _, class_to_idx, _ = get_dataloaders(
        class_mapping_path=config.class_mapping_path,
    )
    num_classes = len(class_to_idx)
    print(f"Classes: {num_classes}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    if num_classes >= len(train_loader.dataset):
        print(
            "Warning: number of classes is greater than or close to the number of "
            "training samples. Accuracy may stay near zero because many classes "
            "have too few images."
        )

    model = build_model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    early_stopping = EarlyStopping(patience=8, mode="max")

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_val_acc = None

    for epoch in range(1, config.num_epochs + 1):
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:03d}/{config.num_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6f}"
        )

        if best_val_acc is None or val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "best_val_acc": best_val_acc,
                    "epoch": epoch,
                },
                config.best_model_path,
            )
            print(f"Saved best model: val_acc={best_val_acc:.4f}")

        if early_stopping.step(val_acc):
            print("Early stopping triggered.")
            break

    save_json(history, config.history_path)
    plot_history(history, config.history_plot_path)
    if best_val_acc is None:
        print("Training finished without completed epochs.")
        print("Model was not saved.")
    else:
        print(f"Training finished. Best val accuracy: {best_val_acc:.4f}")
        print(f"Model saved to: {config.best_model_path}")


if __name__ == "__main__":
    main()
