from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def save_csv_rows(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def reset_dir(path: str | Path) -> None:
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def clamp_bbox_xyxy(
    bbox: list[float],
    width: int,
    height: int,
) -> list[float] | None:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(width), float(x1)))
    y1 = max(0.0, min(float(height), float(y1)))
    x2 = max(0.0, min(float(width), float(x2)))
    y2 = max(0.0, min(float(height), float(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def xywh_to_xyxy(
    bbox: list[float],
    width: int,
    height: int,
) -> list[float] | None:
    x, y, w, h = [float(value) for value in bbox]
    if max(abs(x), abs(y), abs(w), abs(h)) <= 1.0:
        x *= width
        w *= width
        y *= height
        h *= height
    return clamp_bbox_xyxy([x, y, x + w, y + h], width, height)


def xyxy_to_yolo(
    bbox: list[float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    box_width = x2 - x1
    box_height = y2 - y1
    cx = x1 + box_width / 2.0
    cy = y1 + box_height / 2.0
    return (
        cx / width,
        cy / height,
        box_width / width,
        box_height / height,
    )


def yolo_to_xyxy(
    bbox: list[float],
    width: int,
    height: int,
) -> list[float] | None:
    cx, cy, box_width, box_height = [float(value) for value in bbox]
    x1 = (cx - box_width / 2.0) * width
    y1 = (cy - box_height / 2.0) * height
    x2 = (cx + box_width / 2.0) * width
    y2 = (cy + box_height / 2.0) * height
    return clamp_bbox_xyxy([x1, y1, x2, y2], width, height)


def split_items(items: list[dict], train_ratio: float, val_ratio: float, seed: int) -> dict[str, list[dict]]:
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def summarize_split(items: list[dict]) -> dict:
    object_counts = [len(item["annotations"]) for item in items]
    class_counter = Counter(
        annotation["class_id"]
        for item in items
        for annotation in item["annotations"]
    )
    return {
        "num_images": len(items),
        "num_bboxes": sum(object_counts),
        "num_classes": len(class_counter),
        "min_objects_per_image": min(object_counts) if object_counts else 0,
        "median_objects_per_image": float(median(object_counts)) if object_counts else 0.0,
        "max_objects_per_image": max(object_counts) if object_counts else 0,
        "class_counts": dict(sorted(class_counter.items())),
    }


def summarize_dataset(splits: dict[str, list[dict]], class_names: list[str]) -> dict:
    return {
        "class_names": class_names,
        "num_classes": len(class_names),
        "splits": {split_name: summarize_split(items) for split_name, items in splits.items()},
    }


def print_summary(summary: dict) -> None:
    print(f"Classes: {summary['num_classes']} {summary['class_names']}")
    for split_name, stats in summary["splits"].items():
        print(
            f"{split_name}: images={stats['num_images']} "
            f"bbox={stats['num_bboxes']} "
            f"objects min/median/max="
            f"{stats['min_objects_per_image']}/"
            f"{stats['median_objects_per_image']:.1f}/"
            f"{stats['max_objects_per_image']}"
        )


def draw_boxes(
    image_path: str | Path,
    gt_boxes: list[dict],
    pred_boxes: list[dict],
    class_names: list[str],
    output_path: str | Path,
    resize_to: tuple[int, int] | None = None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    if resize_to is not None:
        image = image.resize(resize_to)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for annotation in gt_boxes:
        box = annotation["bbox"]
        label = class_names[annotation["class_id"]]
        draw.rectangle(box, outline="lime", width=3)
        draw.text((box[0], max(0, box[1] - 12)), f"GT {label}", fill="lime", font=font)

    for prediction in pred_boxes:
        box = prediction["bbox"]
        label = class_names[prediction["class_id"]]
        score = prediction.get("score", 0.0)
        draw.rectangle(box, outline="red", width=3)
        draw.text(
            (box[0], box[3] + 2),
            f"PR {label} {score:.2f}",
            fill="red",
            font=font,
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
