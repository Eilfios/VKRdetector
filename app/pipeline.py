from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import config as training_config
from app import app_config
from app.metadata import VoiceActorMetadata
from model import build_model
from utils import load_json

_ultralytics_config_dir = app_config.output_dir / "ultralytics_config"
_ultralytics_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ultralytics_config_dir))
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", str(_ultralytics_config_dir))

from ultralytics import YOLO


@dataclass
class DetectionCandidate:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int


@dataclass
class RecognitionResult:
    found: bool
    message: str
    bbox: tuple[int, int, int, int] | None = None
    detector_confidence: float | None = None
    top1_class: str | None = None
    top1_probability: float | None = None
    top3: list[dict] | None = None
    metadata: dict | None = None


class PokemonRecognitionPipeline:
    def __init__(self, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.metadata = VoiceActorMetadata(app_config.metadata_path)
        self.detector = self._load_detector(app_config.detector_checkpoint_path)
        self.classifier, self.idx_to_class = self._load_classifier(
            app_config.classifier_checkpoint_path,
            app_config.classifier_mapping_path,
        )
        self.classifier_transform = self._build_classifier_transform()

    def _load_detector(self, checkpoint_path: Path) -> YOLO:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Detector checkpoint not found: {checkpoint_path}")
        return YOLO(str(checkpoint_path))

    def _load_classifier(self, checkpoint_path: Path, mapping_path: Path):
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")
        if not mapping_path.exists():
            raise FileNotFoundError(f"Classifier class mapping not found: {mapping_path}")

        mapping = load_json(mapping_path)
        idx_to_class = {int(key): value for key, value in mapping["idx_to_class"].items()}

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model_name = checkpoint.get("model_name", "efficientnet_b1")
        model = build_model(
            num_classes=len(idx_to_class),
            model_name=model_name,
            pretrained=False,
            finetune_mode=checkpoint.get("finetune_mode", "finetune"),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model, idx_to_class

    @staticmethod
    def _build_classifier_transform():
        steps = [
            transforms.Resize((app_config.classifier_image_size, app_config.classifier_image_size)),
            transforms.ToTensor(),
        ]
        if app_config.classifier_use_normalize:
            steps.append(
                transforms.Normalize(
                    app_config.classifier_normalize_mean,
                    app_config.classifier_normalize_std,
                )
            )
        return transforms.Compose(steps)

    def detect(self, frame_bgr: np.ndarray) -> list[DetectionCandidate]:
        results = self.detector.predict(
            source=frame_bgr,
            conf=app_config.detector_conf_threshold,
            iou=app_config.detector_iou_threshold,
            verbose=False,
            device=0 if self.device.type == "cuda" else "cpu",
        )
        if not results:
            return []

        candidates = []
        boxes = results[0].boxes
        if boxes is None:
            return []

        frame_height, frame_width = frame_bgr.shape[:2]
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().tolist()
            x1 = max(0, min(frame_width - 1, int(round(x1))))
            y1 = max(0, min(frame_height - 1, int(round(y1))))
            x2 = max(0, min(frame_width, int(round(x2))))
            y2 = max(0, min(frame_height, int(round(y2))))
            if x2 <= x1 or y2 <= y1:
                continue
            candidates.append(
                DetectionCandidate(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf[0].detach().cpu().item()),
                    class_id=int(box.cls[0].detach().cpu().item()),
                )
            )
        return sorted(candidates, key=lambda item: item.confidence, reverse=True)

    @torch.no_grad()
    def classify_crop(self, crop_bgr: np.ndarray, top_k: int = 3) -> list[dict]:
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(crop_rgb)
        tensor = self.classifier_transform(image).unsqueeze(0).to(self.device)
        logits = self.classifier(tensor)
        probabilities = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probabilities, k=min(top_k, probabilities.size(1)), dim=1)

        predictions = []
        for probability, class_idx in zip(top_probs[0].cpu().tolist(), top_indices[0].cpu().tolist()):
            predictions.append(
                {
                    "class_name": self.idx_to_class[class_idx],
                    "probability": float(probability),
                }
            )
        return predictions

    def recognize_frame(self, frame_bgr: np.ndarray, audio_track: str) -> RecognitionResult:
        if frame_bgr is None:
            return RecognitionResult(found=False, message="No frame available.")

        detections = self.detect(frame_bgr)
        if not detections:
            return RecognitionResult(found=False, message="Pokemon not found.")

        best = detections[0]
        x1, y1, x2, y2 = best.bbox
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return RecognitionResult(found=False, message="Invalid detector crop.")

        top3 = self.classify_crop(crop, top_k=3)
        top1 = top3[0]
        metadata = self.metadata.lookup(
            top1["class_name"],
            audio_track,
            fallback_track=app_config.fallback_audio_track,
        )
        return RecognitionResult(
            found=True,
            message="Pokemon recognized.",
            bbox=best.bbox,
            detector_confidence=best.confidence,
            top1_class=top1["class_name"],
            top1_probability=top1["probability"],
            top3=top3,
            metadata=metadata,
        )


def draw_recognition_result(frame_bgr: np.ndarray, result: RecognitionResult) -> np.ndarray:
    output = frame_bgr.copy()
    if not result.found or result.bbox is None:
        cv2.putText(output, result.message, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        return output

    x1, y1, x2, y2 = result.bbox
    label = (
        f"{result.top1_class} "
        f"cls={result.top1_probability:.2f} "
        f"det={result.detector_confidence:.2f}"
    )
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        output,
        label,
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2,
    )
    return output
