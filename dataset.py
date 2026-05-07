from __future__ import annotations

from collections import Counter
from statistics import median
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config
from utils import save_json


def _normalize_if_enabled(
    steps: list,
    use_normalize: bool | None = None,
    normalize_mean: tuple[float, float, float] | None = None,
    normalize_std: tuple[float, float, float] | None = None,
) -> list:
    enabled = config.use_normalize if use_normalize is None else use_normalize
    if enabled:
        steps.append(
            transforms.Normalize(
                normalize_mean or config.normalize_mean,
                normalize_std or config.normalize_std,
            )
        )
    return steps


def get_train_transform(
    augmentation_mode: str | None = None,
    image_size: int | None = None,
    use_normalize: bool | None = None,
) -> transforms.Compose:
    mode = augmentation_mode or config.augmentation_mode
    size = image_size or config.image_size

    if mode == "light":
        steps = [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
    elif mode == "medium":
        steps = [
            transforms.Resize((size, size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1,
                saturation=0.1,
                hue=0.02,
            ),
            transforms.ToTensor(),
        ]
    else:
        raise ValueError("augmentation_mode must be 'light' or 'medium'")

    return transforms.Compose(_normalize_if_enabled(steps, use_normalize=use_normalize))


def get_eval_transform(
    image_size: int | None = None,
    use_normalize: bool | None = None,
) -> transforms.Compose:
    size = image_size or config.image_size
    steps = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ]
    return transforms.Compose(_normalize_if_enabled(steps, use_normalize=use_normalize))


def _validate_split_classes(
    train_dataset: datasets.ImageFolder,
    val_dataset: datasets.ImageFolder,
    test_dataset: datasets.ImageFolder,
) -> None:
    train_mapping = train_dataset.class_to_idx
    for split_name, split_dataset in (("val", val_dataset), ("test", test_dataset)):
        if split_dataset.class_to_idx != train_mapping:
            raise ValueError(
                f"class_to_idx mismatch in {split_name} split. "
                "Train, val and test must contain the same class directories "
                "with identical class ordering."
            )


def _split_stats(dataset: datasets.ImageFolder) -> dict:
    counts = Counter(dataset.targets)
    values = list(counts.values())
    return {
        "num_images": len(dataset),
        "num_classes": len(dataset.classes),
        "min_images_per_class": min(values) if values else 0,
        "max_images_per_class": max(values) if values else 0,
        "median_images_per_class": float(median(values)) if values else 0.0,
    }


def get_dataset_summary(
    train_dataset: datasets.ImageFolder,
    val_dataset: datasets.ImageFolder,
    test_dataset: datasets.ImageFolder,
) -> dict:
    return {
        "train": _split_stats(train_dataset),
        "val": _split_stats(val_dataset),
        "test": _split_stats(test_dataset),
    }


def print_dataset_summary(summary: dict) -> None:
    for split_name in ("train", "val", "test"):
        stats = summary[split_name]
        print(
            f"{split_name}: images={stats['num_images']} "
            f"classes={stats['num_classes']} "
            f"min/median/max per class="
            f"{stats['min_images_per_class']}/"
            f"{stats['median_images_per_class']:.1f}/"
            f"{stats['max_images_per_class']}"
        )


def save_class_mapping(class_to_idx: dict[str, int], output_path: str | Path) -> None:
    idx_to_class = {idx: class_name for class_name, idx in class_to_idx.items()}
    save_json(
        {
            "class_to_idx": class_to_idx,
            "idx_to_class": {str(k): v for k, v in idx_to_class.items()},
        },
        output_path,
    )


def get_datasets(
    augmentation_mode: str | None = None,
    image_size: int | None = None,
    use_normalize: bool | None = None,
) -> tuple[datasets.ImageFolder, datasets.ImageFolder, datasets.ImageFolder, dict[str, int], dict[int, str]]:
    train_dataset = datasets.ImageFolder(
        config.train_dir,
        transform=get_train_transform(
            augmentation_mode=augmentation_mode,
            image_size=image_size,
            use_normalize=use_normalize,
        ),
    )
    val_dataset = datasets.ImageFolder(
        config.val_dir,
        transform=get_eval_transform(image_size=image_size, use_normalize=use_normalize),
    )
    test_dataset = datasets.ImageFolder(
        config.test_dir,
        transform=get_eval_transform(image_size=image_size, use_normalize=use_normalize),
    )

    _validate_split_classes(train_dataset, val_dataset, test_dataset)

    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {idx: class_name for class_name, idx in class_to_idx.items()}
    return train_dataset, val_dataset, test_dataset, class_to_idx, idx_to_class


def make_dataloaders(
    train_dataset: datasets.ImageFolder,
    val_dataset: datasets.ImageFolder,
    test_dataset: datasets.ImageFolder,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    pin_memory = torch.cuda.is_available()
    return (
        DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
        DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        ),
    )


def get_dataloaders(
    batch_size: int | None = None,
    class_mapping_path: str | Path | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, int], dict[int, str]]:
    train_dataset, val_dataset, test_dataset, class_to_idx, idx_to_class = get_datasets()

    if class_mapping_path is not None:
        save_class_mapping(class_to_idx, class_mapping_path)

    train_loader, val_loader, test_loader = make_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=batch_size or config.get_batch_size("custom_residual_cnn"),
    )
    return train_loader, val_loader, test_loader, class_to_idx, idx_to_class
