from __future__ import annotations

from pathlib import Path

import yaml
from datasets import Dataset, concatenate_datasets, load_dataset
from PIL import Image

from detection import detection_config as cfg
from detection.detection_utils import (
    IMAGE_EXTENSIONS,
    print_summary,
    reset_dir,
    save_json,
    split_items,
    summarize_dataset,
    yolo_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_yolo,
)


def _merge_dataset_splits(dataset_dict) -> Dataset:
    splits = [split for split in dataset_dict.values() if len(split) > 0]
    if not splits:
        raise ValueError("Downloaded dataset contains no non-empty splits.")
    if len(splits) == 1:
        return splits[0]
    return concatenate_datasets(splits)


def _extract_objects(sample: dict) -> tuple[list[list[float]], list]:
    objects = sample.get("objects") or sample.get("annotations")
    if objects is None:
        raise ValueError(
            "Cannot find object annotations. Expected an 'objects' or 'annotations' field."
        )

    if isinstance(objects, dict):
        bboxes = objects.get("bbox") or objects.get("bboxes") or objects.get("boxes")
        categories = (
            objects.get("category")
            or objects.get("categories")
            or objects.get("category_id")
            or objects.get("class_id")
            or objects.get("labels")
        )
    elif isinstance(objects, list):
        bboxes = [item.get("bbox") or item.get("box") for item in objects]
        categories = [
            item.get("category")
            if item.get("category") is not None
            else item.get("category_id", item.get("class_id", item.get("label", 0)))
            for item in objects
        ]
    else:
        raise ValueError(f"Unsupported annotation object type: {type(objects)}")

    if bboxes is None or categories is None:
        raise ValueError("Annotation field does not contain bbox/category data.")
    return list(bboxes), list(categories)


def _category_to_name(category, features) -> str:
    if isinstance(category, str):
        return category

    try:
        object_feature = features["objects"]
        if hasattr(object_feature, "feature"):
            object_feature = object_feature.feature
        category_feature = object_feature["category"]
        return category_feature.int2str(category)
    except Exception:
        return str(category)


def _prepare_items(dataset: Dataset) -> tuple[list[dict], list[str]]:
    items = []
    class_to_idx: dict[str, int] = {}

    for index, sample in enumerate(dataset):
        image = sample.get("image")
        if image is None:
            raise ValueError("Dataset sample has no 'image' field.")

        image = image.convert("RGB")
        width, height = image.size
        bboxes, categories = _extract_objects(sample)
        annotations = []

        for bbox, category in zip(bboxes, categories):
            if cfg.detection_single_class:
                class_name = cfg.single_class_name
            else:
                class_name = _category_to_name(category, dataset.features)

            if class_name not in class_to_idx:
                class_to_idx[class_name] = len(class_to_idx)

            xyxy = xywh_to_xyxy(bbox, width, height)
            if xyxy is None:
                continue

            annotations.append(
                {
                    "bbox": xyxy,
                    "class_id": class_to_idx[class_name],
                }
            )

        if not annotations:
            continue

        items.append(
            {
                "id": f"image_{index:06d}",
                "image": image,
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )

    if not items:
        raise ValueError("No valid annotated images found after bbox validation.")

    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    return items, class_names


def _load_yolo_names(source_dir: Path) -> list[str]:
    yaml_path = source_dir / "data.yaml"
    if not yaml_path.exists():
        return []
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names", [])
    if isinstance(names, dict):
        return [name for _, name in sorted((int(k), v) for k, v in names.items())]
    return list(names)


def _find_local_yolo_source() -> Path | None:
    candidates = [
        cfg.local_yolo_source_dir,
        cfg.detection_root / "pokemon-clb9k",
        cfg.detection_root / "raw" / "pokemon-clb9k",
    ]
    for candidate in candidates:
        if (candidate / "data.yaml").exists():
            return candidate

    if cfg.detection_root.exists():
        for yaml_path in cfg.detection_root.rglob("data.yaml"):
            return yaml_path.parent
    return None


def _label_path_for_image(source_dir: Path, image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return source_dir / "labels" / f"{image_path.stem}.txt"


def _prepare_items_from_local_yolo(source_dir: Path) -> tuple[list[dict], list[str]]:
    source_dir = source_dir.resolve()
    source_names = _load_yolo_names(source_dir)
    image_paths = [
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    items = []
    seen_class_ids = set()
    for index, image_path in enumerate(sorted(image_paths)):
        label_path = _label_path_for_image(source_dir, image_path)
        if not label_path.exists():
            continue

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        annotations = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            source_class_id = int(float(parts[0]))
            class_id = 0 if cfg.detection_single_class else source_class_id
            xyxy = yolo_to_xyxy([float(value) for value in parts[1:5]], width, height)
            if xyxy is None:
                continue
            seen_class_ids.add(class_id)
            annotations.append({"bbox": xyxy, "class_id": class_id})

        if not annotations:
            continue
        items.append(
            {
                "id": f"image_{index:06d}",
                "image": image,
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )

    if not items:
        raise ValueError(f"No valid YOLO images/labels found in {source_dir}")

    if cfg.detection_single_class:
        class_names = [cfg.single_class_name]
    elif source_names:
        class_names = source_names
    else:
        class_names = [str(class_id) for class_id in sorted(seen_class_ids)]
    return items, class_names


def _write_prepared_dataset(splits: dict[str, list[dict]], class_names: list[str]) -> dict:
    reset_dir(cfg.yolo_root)
    cfg.frcnn_root.mkdir(parents=True, exist_ok=True)

    annotations_for_json = {
        "class_names": class_names,
        "splits": {},
    }

    for split_name, items in splits.items():
        image_dir = cfg.yolo_root / "images" / split_name
        label_dir = cfg.yolo_root / "labels" / split_name
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        annotations_for_json["splits"][split_name] = []

        for item in items:
            image_path = image_dir / f"{item['id']}.jpg"
            label_path = label_dir / f"{item['id']}.txt"
            item["image"].save(image_path, quality=95)

            yolo_lines = []
            for annotation in item["annotations"]:
                cx, cy, width, height = xyxy_to_yolo(
                    annotation["bbox"],
                    item["width"],
                    item["height"],
                )
                yolo_lines.append(
                    f"{annotation['class_id']} {cx:.8f} {cy:.8f} {width:.8f} {height:.8f}"
                )
            label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

            annotations_for_json["splits"][split_name].append(
                {
                    "id": item["id"],
                    "image_path": str(image_path),
                    "width": item["width"],
                    "height": item["height"],
                    "annotations": item["annotations"],
                }
            )

    yolo_path = cfg.yolo_root.relative_to(cfg.project_dir).as_posix()
    yaml_text = "\n".join(
        [
            f"path: {yolo_path}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            f"nc: {len(class_names)}",
            f"names: {class_names}",
            "",
        ]
    )
    cfg.yolo_data_yaml_path.write_text(yaml_text, encoding="utf-8")

    save_json(annotations_for_json, cfg.annotations_path)
    return annotations_for_json


def prepare_dataset() -> dict:
    local_source = _find_local_yolo_source()
    if local_source is not None:
        print(f"Loading local YOLO source: {local_source}")
        items, class_names = _prepare_items_from_local_yolo(local_source)
    else:
        print(f"Loading dataset: {cfg.dataset_name}")
        try:
            dataset_dict = load_dataset(cfg.dataset_name)
        except Exception as error:
            raise RuntimeError(
                "Could not load dataset via Hugging Face datasets. "
                f"If {cfg.dataset_name} is only available through Roboflow, "
                "download/export it as YOLOv8 and place it in "
                f"{cfg.local_yolo_source_dir}."
            ) from error

        dataset = _merge_dataset_splits(dataset_dict)
        print(f"Loaded annotated source images: {len(dataset)}")
        items, class_names = _prepare_items(dataset)

    splits = split_items(items, cfg.train_ratio, cfg.val_ratio, cfg.random_seed)
    prepared_annotations = _write_prepared_dataset(splits, class_names)

    summary = summarize_dataset(
        {
            split_name: prepared_annotations["splits"][split_name]
            for split_name in ("train", "val", "test")
        },
        class_names,
    )
    save_json(summary, cfg.summary_path)
    print_summary(summary)
    print(f"YOLO data yaml: {cfg.yolo_data_yaml_path}")
    print(f"Faster R-CNN annotations: {cfg.annotations_path}")
    return summary


def main() -> None:
    prepare_dataset()


if __name__ == "__main__":
    main()
