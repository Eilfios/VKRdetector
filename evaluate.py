from __future__ import annotations

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn

import config
from dataset import get_dataloaders
from model import build_model
from utils import load_json, set_seed


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_targets = []
    all_preds = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        all_targets.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        all_targets,
        all_preds,
    )


def save_confusion_matrix(y_true: list[int], y_pred: list[int], idx_to_class: dict[int, str]) -> None:
    num_classes = len(idx_to_class)

    # Large class counts make a labeled confusion matrix unreadable.
    show_labels = num_classes <= 40
    labels = list(range(num_classes))
    display_labels = [idx_to_class[i] for i in labels] if show_labels else None

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig_size = (14, 14) if show_labels else (10, 10)
    fig, ax = plt.subplots(figsize=fig_size)
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=display_labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=True)
    plt.tight_layout()

    config.confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.confusion_matrix_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_loader, class_to_idx, idx_to_class = get_dataloaders(
        class_mapping_path=config.class_mapping_path,
    )
    checkpoint = torch.load(config.best_model_path, map_location=device)

    model = build_model(
        num_classes=checkpoint.get("num_classes", len(class_to_idx)),
        model_name=checkpoint.get("model_name", config.default_model_name),
        pretrained=False,
        finetune_mode=checkpoint.get("finetune_mode", config.pretrained_finetune_mode),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    mapping = load_json(config.class_mapping_path)
    idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}
    save_confusion_matrix(y_true, y_pred, idx_to_class)
    print(f"Confusion matrix saved to: {config.confusion_matrix_path}")


if __name__ == "__main__":
    main()
