from __future__ import annotations

from pathlib import Path

import torch

from detection.detection_utils import draw_boxes, save_json


def box_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_predictions(
    gt_boxes: list[dict],
    pred_boxes: list[dict],
    iou_threshold: float,
) -> tuple[int, int, int, list[dict]]:
    matched_gt = set()
    true_positive = 0
    false_positive = 0
    prediction_records = []

    for prediction in sorted(pred_boxes, key=lambda item: item["score"], reverse=True):
        best_iou = 0.0
        best_gt_index = None
        for gt_index, gt in enumerate(gt_boxes):
            if gt_index in matched_gt or gt["class_id"] != prediction["class_id"]:
                continue
            iou = box_iou(gt["bbox"], prediction["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        is_tp = best_gt_index is not None and best_iou >= iou_threshold
        if is_tp:
            matched_gt.add(best_gt_index)
            true_positive += 1
        else:
            false_positive += 1

        prediction_records.append(
            {
                "score": prediction["score"],
                "is_tp": is_tp,
            }
        )

    false_negative = len(gt_boxes) - len(matched_gt)
    return true_positive, false_positive, false_negative, prediction_records


def compute_ap50(prediction_records: list[dict], total_gt: int) -> float:
    if total_gt == 0 or not prediction_records:
        return 0.0

    sorted_records = sorted(prediction_records, key=lambda item: item["score"], reverse=True)
    tp = 0
    fp = 0
    precisions = []
    recalls = []

    for record in sorted_records:
        if record["is_tp"]:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / max(tp + fp, 1))
        recalls.append(tp / total_gt)

    ap = 0.0
    previous_recall = 0.0
    for precision, recall in zip(precisions, recalls):
        ap += precision * max(0.0, recall - previous_recall)
        previous_recall = recall
    return ap


@torch.no_grad()
def evaluate_frcnn(
    model,
    dataloader,
    device: torch.device,
    class_names: list[str],
    score_threshold: float,
    iou_threshold: float,
    predictions_dir: str | Path | None = None,
    max_visualizations: int = 15,
) -> dict:
    model.eval()
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    all_prediction_records = []
    visualized = 0
    predictions_for_json = []

    for images, targets in dataloader:
        images = [image.to(device) for image in images]
        outputs = model(images)

        for image, target, output in zip(images, targets, outputs):
            gt_boxes = [
                {
                    "bbox": box.cpu().tolist(),
                    "class_id": int(label.item()) - 1,
                }
                for box, label in zip(target["boxes"], target["labels"])
            ]
            pred_boxes = []
            for box, label, score in zip(output["boxes"], output["labels"], output["scores"]):
                score_value = float(score.item())
                if score_value < score_threshold:
                    continue
                pred_boxes.append(
                    {
                        "bbox": box.cpu().tolist(),
                        "class_id": int(label.item()) - 1,
                        "score": score_value,
                    }
                )

            tp, fp, fn, records = match_predictions(gt_boxes, pred_boxes, iou_threshold)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_gt += len(gt_boxes)
            all_prediction_records.extend(records)

            source_path = target["source_image_path"]
            predictions_for_json.append(
                {
                    "image_path": source_path,
                    "ground_truth": gt_boxes,
                    "predictions": pred_boxes,
                }
            )

            if predictions_dir is not None and visualized < max_visualizations:
                _, image_height, image_width = image.shape
                draw_boxes(
                    source_path,
                    gt_boxes,
                    pred_boxes,
                    class_names,
                    Path(predictions_dir) / f"prediction_{visualized:03d}.jpg",
                    resize_to=(image_width, image_height),
                )
                visualized += 1

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    ap50 = compute_ap50(all_prediction_records, total_gt)

    metrics = {
        "precision": precision,
        "recall": recall,
        "mAP50": ap50,
        "mAP50_95": None,
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "num_ground_truth": total_gt,
    }

    if predictions_dir is not None:
        save_json(predictions_for_json, Path(predictions_dir) / "predictions.json")
    return metrics
