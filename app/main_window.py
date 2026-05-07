from __future__ import annotations

import json
from datetime import datetime

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app import app_config
from app.pipeline import PokemonRecognitionPipeline, RecognitionResult, draw_recognition_result
from app.video_controller import VideoController


def frame_to_pixmap(frame_bgr: np.ndarray, max_width: int, max_height: int) -> QPixmap:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    height, width, channels = frame_rgb.shape
    bytes_per_line = channels * width
    image = QImage(frame_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(image.copy())
    return pixmap.scaled(max_width, max_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Pokemon Detector and Recognizer")
        self.resize(1280, 820)

        self.video = VideoController()
        self.pipeline: PokemonRecognitionPipeline | None = None
        self.last_result: RecognitionResult | None = None
        self.display_frame: np.ndarray | None = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)
        self._build_ui()
        self._set_status("Application started. Open a video to begin.")

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QHBoxLayout(central)

        left_layout = QVBoxLayout()
        self.video_label = QLabel("Open a video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(800, 560)
        self.video_label.setStyleSheet("background: #1f1f1f; color: #ddd; border: 1px solid #444;")
        left_layout.addWidget(self.video_label, stretch=1)

        controls = QHBoxLayout()
        self.open_button = QPushButton("Open Video")
        self.play_button = QPushButton("Play")
        self.pause_button = QPushButton("Pause")
        self.prev_button = QPushButton("Previous Frame")
        self.next_button = QPushButton("Next Frame")
        self.detect_button = QPushButton("Detect / Recognize")
        for button in (
            self.open_button,
            self.play_button,
            self.pause_button,
            self.prev_button,
            self.next_button,
            self.detect_button,
        ):
            controls.addWidget(button)
        left_layout.addLayout(controls)

        right_layout = QVBoxLayout()
        options_group = QGroupBox("Options")
        options_layout = QVBoxLayout(options_group)
        self.audio_combo = QComboBox()
        self.audio_combo.addItems(app_config.audio_tracks)
        self.draw_bbox_checkbox = QCheckBox("Draw bbox")
        self.draw_bbox_checkbox.setChecked(True)
        self.save_button = QPushButton("Save current frame result")
        options_layout.addWidget(QLabel("Audio track"))
        options_layout.addWidget(self.audio_combo)
        options_layout.addWidget(self.draw_bbox_checkbox)
        options_layout.addWidget(self.save_button)
        right_layout.addWidget(options_group)

        result_group = QGroupBox("Result")
        result_layout = QVBoxLayout(result_group)
        self.status_label = QLabel("")
        self.detector_label = QLabel("Detector: -")
        self.classifier_label = QLabel("Classifier: -")
        self.metadata_label = QLabel("Voice actor: -")
        self.top3_text = QTextEdit()
        self.top3_text.setReadOnly(True)
        self.top3_text.setMinimumHeight(180)
        result_layout.addWidget(self.status_label)
        result_layout.addWidget(self.detector_label)
        result_layout.addWidget(self.classifier_label)
        result_layout.addWidget(self.metadata_label)
        result_layout.addWidget(QLabel("Top-3 predictions"))
        result_layout.addWidget(self.top3_text)
        right_layout.addWidget(result_group, stretch=1)

        root_layout.addLayout(left_layout, stretch=4)
        root_layout.addLayout(right_layout, stretch=1)
        self.setCentralWidget(central)

        self.open_button.clicked.connect(self.open_video)
        self.play_button.clicked.connect(self.play_video)
        self.pause_button.clicked.connect(self.pause_video)
        self.prev_button.clicked.connect(self.previous_frame)
        self.next_button.clicked.connect(self.next_frame)
        self.detect_button.clicked.connect(self.detect_current_frame)
        self.save_button.clicked.connect(self.save_current_result)

    def _set_status(self, text: str) -> None:
        self.status_label.setText(f"Status: {text}")

    def _ensure_pipeline(self) -> bool:
        if self.pipeline is not None:
            return True
        try:
            self._set_status("Loading models...")
            self.pipeline = PokemonRecognitionPipeline()
            self._set_status(f"Models loaded on {self.pipeline.device}.")
            return True
        except Exception as error:
            QMessageBox.critical(self, "Model loading error", str(error))
            self._set_status("Model loading failed.")
            return False

    def _show_frame(self, frame_bgr: np.ndarray) -> None:
        self.display_frame = frame_bgr.copy()
        pixmap = frame_to_pixmap(frame_bgr, self.video_label.width(), self.video_label.height())
        self.video_label.setPixmap(pixmap)

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open video",
            "",
            "Video files (*.mp4 *.avi *.mkv *.mov *.wmv);;All files (*.*)",
        )
        if not path:
            return
        if not self.video.open(path):
            QMessageBox.warning(self, "Video error", "Could not open selected video.")
            self._set_status("Video open failed.")
            return
        self.timer.stop()
        self.last_result = None
        self._show_frame(self.video.current_frame)
        self._set_status(f"Video loaded: {path}")

    def play_video(self) -> None:
        if self.video.capture is None:
            self._set_status("Open a video first.")
            return
        interval = int(1000 / max(self.video.fps, 1))
        self.timer.start(interval)
        self._set_status("Playing.")

    def pause_video(self) -> None:
        self.timer.stop()
        self._set_status("Paused.")

    def _on_timer_tick(self) -> None:
        if self.video.read_next():
            self._show_frame(self.video.current_frame)
        else:
            self.timer.stop()
            self._set_status("End of video.")

    def next_frame(self) -> None:
        self.timer.stop()
        if self.video.read_next():
            self._show_frame(self.video.current_frame)
            self._set_status("Next frame.")
        else:
            self._set_status("Could not read next frame.")

    def previous_frame(self) -> None:
        self.timer.stop()
        if self.video.previous_frame():
            self._show_frame(self.video.current_frame)
            self._set_status("Previous frame.")
        else:
            self._set_status("Previous frame is not available for this video.")

    def detect_current_frame(self) -> None:
        self.timer.stop()
        if self.video.current_frame is None:
            self._set_status("No frame available.")
            return
        if not self._ensure_pipeline():
            return

        self._set_status("Detection running...")
        frame = self.video.current_frame.copy()
        audio_track = self.audio_combo.currentText()
        try:
            result = self.pipeline.recognize_frame(frame, audio_track)
        except Exception as error:
            QMessageBox.critical(self, "Inference error", str(error))
            self._set_status("Inference failed.")
            return

        self.last_result = result
        if result.found and self.draw_bbox_checkbox.isChecked():
            frame = draw_recognition_result(frame, result)
        elif not result.found:
            frame = draw_recognition_result(frame, result)
        self._show_frame(frame)
        self._update_result_panel(result)

    def _update_result_panel(self, result: RecognitionResult) -> None:
        self._set_status(result.message)
        if not result.found:
            self.detector_label.setText("Detector: pokemon not found")
            self.classifier_label.setText("Classifier: -")
            self.metadata_label.setText("Voice actor: -")
            self.top3_text.setPlainText("")
            return

        self.detector_label.setText(f"Detector bbox confidence: {result.detector_confidence:.3f}")
        self.classifier_label.setText(
            f"Classifier: {result.top1_class} ({result.top1_probability:.3f})"
        )
        metadata = result.metadata or {}
        self.metadata_label.setText(
            f"Voice actor [{metadata.get('audio_track', '-')}] "
            f"{metadata.get('voice_actor', '-')}"
        )
        lines = [
            f"{index}. {item['class_name']}: {item['probability']:.4f}"
            for index, item in enumerate(result.top3 or [], start=1)
        ]
        self.top3_text.setPlainText("\n".join(lines))

    def save_current_result(self) -> None:
        if self.display_frame is None:
            self._set_status("No displayed frame to save.")
            return

        app_config.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_path = app_config.output_dir / f"frame_result_{stamp}.jpg"
        json_path = app_config.output_dir / f"frame_result_{stamp}.json"
        cv2.imwrite(str(image_path), self.display_frame)

        payload = {}
        if self.last_result is not None:
            payload = {
                "found": self.last_result.found,
                "message": self.last_result.message,
                "bbox": self.last_result.bbox,
                "detector_confidence": self.last_result.detector_confidence,
                "top1_class": self.last_result.top1_class,
                "top1_probability": self.last_result.top1_probability,
                "top3": self.last_result.top3,
                "metadata": self.last_result.metadata,
            }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._set_status(f"Saved: {image_path}")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.video.release()
        event.accept()
