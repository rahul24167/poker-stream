from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2

from .models import SeatConfig


def resolve_v4l2_device(device: str) -> str | int:
    """Resolve /dev/v4l/by-path or /dev/videoX symlink cleanly for OpenCV."""
    if device.isdigit():
        return int(device)
    p = Path(device)
    if p.exists():
        return str(p.resolve()) if p.is_symlink() else str(p)
    return device


class VideoAcquisition:
    """OpenCV camera reader supporting MJPG, manual exposure, fixed focus, and ROI clamping."""

    def __init__(self, seat: SeatConfig) -> None:
        self.seat = seat
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        self.close()
        target = resolve_v4l2_device(self.seat.device)
        backend = cv2.CAP_V4L2 if isinstance(target, str) and os.name == "posix" else cv2.CAP_ANY
        cap = cv2.VideoCapture(target, backend)
        if not cap.isOpened():
            cap.release()
            return False

        # Prefer MJPG so two USB webcams share USB bandwidth cleanly at 720p30
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.seat.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.seat.height)
        cap.set(cv2.CAP_PROP_FPS, self.seat.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        if not self.seat.autofocus:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        if self.seat.manual_exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            cap.set(cv2.CAP_PROP_EXPOSURE, float(self.seat.manual_exposure))

        self._cap = cap
        return True

    def read(self) -> tuple[bool, Any]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def compute_roi_box(frame_w: int, frame_h: int, roi_norm: list[float] | None) -> tuple[int, int, int, int]:
    """Convert normalized [x0, y0, x1, y1] ROI into clamped (x, y, w, h) pixel coordinates."""
    if not roi_norm or len(roi_norm) != 4:
        return 0, 0, frame_w, frame_h
    x0 = max(0, min(frame_w - 1, int(roi_norm[0] * frame_w)))
    y0 = max(0, min(frame_h - 1, int(roi_norm[1] * frame_h)))
    x1 = max(x0 + 1, min(frame_w, int(roi_norm[2] * frame_w)))
    y1 = max(y0 + 1, min(frame_h, int(roi_norm[3] * frame_h)))
    return x0, y0, x1 - x0, y1 - y0
