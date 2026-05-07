from __future__ import annotations

from pathlib import Path


project_dir = Path(__file__).resolve().parents[1]

detector_checkpoint_path = project_dir / "artifacts" / "detection" / "yolov8s" / "checkpoints" / "best.pt"
classifier_checkpoint_path = project_dir / "artifacts" / "efficientnet_b1" / "checkpoints" / "best_model.pt"
classifier_mapping_path = project_dir / "artifacts" / "efficientnet_b1" / "metrics" / "class_mapping.json"
metadata_path = project_dir / "app" / "metadata" / "voice_actors.json"

output_dir = project_dir / "artifacts" / "app_outputs"

detector_conf_threshold = 0.25
detector_iou_threshold = 0.45
classifier_image_size = 224
classifier_use_normalize = True
classifier_normalize_mean = (0.485, 0.456, 0.406)
classifier_normalize_std = (0.229, 0.224, 0.225)

audio_tracks = ["jp", "en", "ru"]
fallback_audio_track = "en"

video_timer_interval_ms = 33
