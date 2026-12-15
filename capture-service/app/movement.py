from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MovementResult:
    moving: bool
    mad: float
    fg_ratio: float


class CardMovementDetector:
    """
    Stage 2: Fast local card-area movement detector using frame differencing
    combined with MOG2 background subtraction.
    """

    def __init__(
        self,
        mad_threshold: float = 3.2,
        fg_ratio_threshold: float = 0.045,
        probe_size: tuple[int, int] = (160, 90),
    ) -> None:
        self.mad_threshold = mad_threshold
        self.fg_ratio_threshold = fg_ratio_threshold
        self.probe_size = probe_size
        self._prev_gray: np.ndarray | None = None
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=28, detectShadows=False
        )

    def reset(self) -> None:
        self._prev_gray = None
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=28, detectShadows=False
        )

    def update(self, roi_bgr: np.ndarray) -> MovementResult:
        small = cv2.resize(roi_bgr, self.probe_size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        fg_mask = self._bg_sub.apply(small)
        fg_ratio = float(np.count_nonzero(fg_mask > 200)) / float(fg_mask.size)

        if self._prev_gray is None:
            self._prev_gray = gray
            return MovementResult(moving=False, mad=0.0, fg_ratio=0.0)

        diff = cv2.absdiff(gray, self._prev_gray)
        mad = float(np.mean(diff))
        self._prev_gray = gray

        moving = mad >= self.mad_threshold or fg_ratio >= self.fg_ratio_threshold
        return MovementResult(moving=moving, mad=mad, fg_ratio=fg_ratio)
