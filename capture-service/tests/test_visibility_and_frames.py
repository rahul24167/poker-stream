from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.frame_buffer import FrameBuffer
from app.movement import CardMovementDetector
from app.visibility import OpenCvCardVisibilityDetector


def test_rolling_frame_buffer_retains_recent_window_with_timestamps() -> None:
    buf = FrameBuffer(max_frames=3)
    for idx, ts in enumerate((1000, 1100, 1200, 1300), start=1):
        buf.push(np.full((10, 10, 3), idx, dtype=np.uint8), ts)

    assert len(buf) == 3
    latest = buf.latest()
    assert latest is not None and latest.timestamp_ms == 1300
    assert [f.timestamp_ms for f in buf.since(1150)] == [1200, 1300]


def test_movement_detector_detects_motion_then_settles() -> None:
    det = CardMovementDetector(mad_threshold=3.0)
    base = np.full((180, 320, 3), 50, dtype=np.uint8)
    moved = base.copy()
    cv2.rectangle(moved, (80, 40), (240, 150), (220, 220, 220), -1)

    assert det.update(base).moving is False
    assert det.update(moved).moving is True
    assert det.update(moved).mad == 0.0


def test_opencv_visibility_detector_loads_templates_and_rejects_blank_table() -> None:
    det = OpenCvCardVisibilityDetector()
    assert len(det._rank_tpls) >= 13
    assert len(det._suit_tpls) >= 4

    blank_wood = np.full((360, 640, 3), (60, 140, 175), dtype=np.uint8)
    res = det.detect(blank_wood)
    assert res.card_visible is False
