from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoController:
    def __init__(self):
        self.capture: cv2.VideoCapture | None = None
        self.video_path: Path | None = None
        self.current_frame: np.ndarray | None = None
        self.current_frame_index = 0
        self.frame_count = 0
        self.fps = 30.0

    def open(self, path: str | Path) -> bool:
        self.release()
        self.video_path = Path(path)
        self.capture = cv2.VideoCapture(str(self.video_path))
        if not self.capture.isOpened():
            self.capture = None
            return False

        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.current_frame_index = 0
        return self.read_next()

    def read_next(self) -> bool:
        if self.capture is None:
            return False
        ok, frame = self.capture.read()
        if not ok:
            return False
        self.current_frame = frame
        self.current_frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES))
        return True

    def seek_frame(self, frame_index: int) -> bool:
        if self.capture is None:
            return False
        frame_index = max(0, min(frame_index, max(0, self.frame_count - 1)))
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        return self.read_next()

    def previous_frame(self) -> bool:
        return self.seek_frame(self.current_frame_index - 2)

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.current_frame = None
        self.current_frame_index = 0
        self.frame_count = 0
