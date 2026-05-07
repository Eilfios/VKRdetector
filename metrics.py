from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn

from utils import save_csv_rows, save_json


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> dict:
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_top3 = 0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        if logits.ndim != 2 or logits.size(1) != num_classes:
            raise ValueError(
                f"Model output dimension mismatch: expected {num_classes} classes, "
                f"got logits shape {tuple(logits.shape)}"
            )

        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)
        top_k = min(3, num_classes)
        top_indices = torch.topk(logits, k=top_k, dim=1).indices

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_top3 += top_indices.eq(labels.unsqueeze(1)).any(dim=1).sum().item()
        total_samples += batch_size

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "top3_accuracy": total_top3 / total_samples,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def build_per_class_accuracy(
    y_true: list[int],
    y_pred: list[int],
    idx_to_class: dict[int, str],
) -> list[dict]:
    totals = Counter(y_true)
    correct = Counter(target for target, pred in zip(y_true, y_pred) if target == pred)

    rows = []
    for class_idx in sorted(idx_to_class):
        total = totals[class_idx]
        num_correct = correct[class_idx]
        rows.append(
            {
                "class_name": idx_to_class[class_idx],
                "num_test_samples": total,
                "correct_predictions": num_correct,
                "class_accuracy": num_correct / total if total else 0.0,
            }
        )
    return rows


def save_per_class_accuracy(rows: list[dict], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    save_json(rows, output_dir / "per_class_accuracy.json")
    save_csv_rows(rows, output_dir / "per_class_accuracy.csv")


def _plot_confusion_matrix(
    matrix: np.ndarray,
    display_labels: list[str] | None,
    output_path: str | Path,
    title: str,
    figsize: tuple[int, int],
    include_values: bool,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=display_labels)
    disp.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=True,
        values_format=".2f",
        include_values=include_values,
    )
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def save_full_normalized_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    idx_to_class: dict[int, str],
    output_path: str | Path,
) -> None:
    labels = list(sorted(idx_to_class))
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    display_labels = [idx_to_class[i] for i in labels] if len(labels) <= 40 else None
    figsize = (16, 16) if display_labels else (12, 10)
    _plot_confusion_matrix(
        matrix,
        display_labels,
        output_path,
        "Normalized confusion matrix",
        figsize,
        include_values=display_labels is not None,
    )


def save_top20_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    idx_to_class: dict[int, str],
    output_path: str | Path,
) -> None:
    top_labels = [class_idx for class_idx, _ in Counter(y_true).most_common(20)]
    matrix = confusion_matrix(y_true, y_pred, labels=top_labels, normalize="true")
    display_labels = [idx_to_class[i] for i in top_labels]
    _plot_confusion_matrix(
        matrix,
        display_labels,
        output_path,
        "Top-20 test classes normalized confusion matrix",
        (14, 12),
        include_values=True,
    )


def build_confused_pairs(
    y_true: list[int],
    y_pred: list[int],
    idx_to_class: dict[int, str],
    limit: int = 30,
) -> list[dict]:
    pair_counts = Counter(
        (target, pred)
        for target, pred in zip(y_true, y_pred)
        if target != pred
    )

    rows = []
    for (target, pred), count in pair_counts.most_common(limit):
        rows.append(
            {
                "true_class": idx_to_class[target],
                "predicted_class": idx_to_class[pred],
                "count": count,
            }
        )
    return rows


def save_confused_pairs(rows: list[dict], output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    save_json(rows, output_dir / "most_confused_pairs.json")
    save_csv_rows(rows, output_dir / "most_confused_pairs.csv")


def save_confusion_artifacts(
    y_true: list[int],
    y_pred: list[int],
    idx_to_class: dict[int, str],
    plots_dir: str | Path,
    metrics_dir: str | Path,
) -> None:
    plots_dir = Path(plots_dir)
    metrics_dir = Path(metrics_dir)
    save_full_normalized_confusion_matrix(
        y_true,
        y_pred,
        idx_to_class,
        plots_dir / "confusion_matrix_full_normalized.png",
    )
    save_top20_confusion_matrix(
        y_true,
        y_pred,
        idx_to_class,
        plots_dir / "confusion_matrix_top20_normalized.png",
    )
    save_confused_pairs(build_confused_pairs(y_true, y_pred, idx_to_class), metrics_dir)
