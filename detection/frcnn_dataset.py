from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F

from detection import detection_config as cfg
from detection.detection_utils import load_json


class PokemonDetectionDataset(Dataset):
    def __init__(self, split: str, image_size: int | None = None):
        annotations = load_json(cfg.annotations_path)
        if split not in annotations["splits"]:
            raise ValueError(f"Unknown split '{split}'. Expected one of {list(annotations['splits'])}.")

        self.class_names = annotations["class_names"]
        self.items = annotations["splits"][split]
        self.image_size = image_size or cfg.image_size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        image = Image.open(item["image_path"]).convert("RGB")
        original_width, original_height = image.size
        image = image.resize((self.image_size, self.image_size))

        scale_x = self.image_size / original_width
        scale_y = self.image_size / original_height

        boxes = []
        labels = []
        for annotation in item["annotations"]:
            x1, y1, x2, y2 = annotation["bbox"]
            boxes.append([x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y])
            # torchvision Faster R-CNN reserves label 0 for background.
            labels.append(annotation["class_id"] + 1)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": torch.as_tensor(
                [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes],
                dtype=torch.float32,
            ),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
            "source_image_path": str(Path(item["image_path"])),
        }
        return F.to_tensor(image), target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def make_frcnn_dataloader(split: str, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = PokemonDetectionDataset(split=split, image_size=cfg.model_configs["fasterrcnn_resnet50_fpn"]["image_size"])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
    )
