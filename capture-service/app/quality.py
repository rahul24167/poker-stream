from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import BoundingBox, BufferedFrame, CandidateFrame, QualityMetrics, VisibilityResult


@dataclass(frozen=True)
class QualityConfig:
    min_sharpness: float = 35.0
    ideal_sharpness: float = 220.0
    min_brightness: float = 50.0
    max_brightness: float = 240.0
    min_visibility: float = 0.15
    max_occlusion: float = 0.55
    min_perspective: float = 0.25


class QualityAssessor:
    """
    Stage 4: Computes the 5 independent image quality metrics on a candidate frame
    (Sharpness, Brightness, Visibility, Occlusion, Perspective) — distinct from
    model detection confidence.
    """

    def __init__(self, cfg: QualityConfig | None = None) -> None:
        self.cfg = cfg or QualityConfig()

    def assess(
        self,
        roi_bgr: np.ndarray,
        visibility: VisibilityResult,
    ) -> QualityMetrics:
        if roi_bgr is None or roi_bgr.size == 0 or visibility.bounding_box is None:
            return QualityMetrics(
                sharpness=0.0,
                brightness=0.0,
                visibility=0.0,
                occlusion=1.0,
                perspective=0.0,
                overall_score=0.0,
                passed=False,
                reject_reason="missing_bounding_box",
            )

        h, w = roi_bgr.shape[:2]
        box = visibility.bounding_box
        x0 = max(0, min(w - 1, box.x))
        y0 = max(0, min(h - 1, box.y))
        x1 = max(x0 + 1, min(w, box.x + box.width))
        y1 = max(y0 + 1, min(h, box.y + box.height))
        crop = roi_bgr[y0:y1, x0:x1]

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        # 1. Sharpness (Laplacian variance)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharp_norm = min(1.0, sharpness / self.cfg.ideal_sharpness)

        # 2. Brightness (mean luma with target comfort band 110..200)
        brightness = float(np.mean(gray))
        if brightness < self.cfg.min_brightness:
            bright_norm = max(0.0, brightness / self.cfg.min_brightness) * 0.4
        elif brightness > self.cfg.max_brightness:
            bright_norm = max(0.0, (255.0 - brightness) / (255.0 - self.cfg.max_brightness)) * 0.4
        elif 105.0 <= brightness <= 205.0:
            bright_norm = 1.0
        elif brightness < 105.0:
            bright_norm = 0.5 + 0.5 * ((brightness - self.cfg.min_brightness) / (105.0 - self.cfg.min_brightness))
        else:
            bright_norm = 0.5 + 0.5 * ((self.cfg.max_brightness - brightness) / (self.cfg.max_brightness - 205.0))

        # 3. Visibility (exposed card area & bright white cardstock proportion)
        box_area_ratio = float((x1 - x0) * (y1 - y0)) / float(max(w * h, 1))
        white_fraction = float(np.count_nonzero((gray >= 120) & (hsv[:, :, 1] <= 80))) / float(gray.size)
        vis_score = min(1.0, (box_area_ratio / 0.16) * 0.5 + (white_fraction / 0.6) * 0.5)

        # 4. Occlusion (finger/skin or deep shadow coverage over card region)
        occlusion = float(max(0.0, min(1.0, visibility.obstruction_ratio)))
        occ_score = 1.0 - occlusion

        # 5. Perspective (aspect compactness & cardstock rectangularity)
        bw = x1 - x0
        bh = y1 - y0
        aspect = min(bw, bh) / float(max(bw, bh, 1))
        # Healthy lifted corner/card fan usually has min/max ratio >= 0.35
        aspect_score = min(1.0, aspect / 0.45)
        perspective = float(0.6 * aspect_score + 0.4 * min(1.0, white_fraction / 0.5))

        reject_reason: str | None = None
        if sharpness < self.cfg.min_sharpness:
            reject_reason = f"blurred(sharpness={sharpness:.1f})"
        elif brightness < self.cfg.min_brightness or brightness > self.cfg.max_brightness:
            reject_reason = f"poor_lighting(brightness={brightness:.1f})"
        elif vis_score < self.cfg.min_visibility:
            reject_reason = f"low_visibility({vis_score:.2f})"
        elif occlusion > self.cfg.max_occlusion:
            reject_reason = f"excessive_occlusion({occlusion:.2f})"
        elif perspective < self.cfg.min_perspective:
            reject_reason = f"bad_perspective({perspective:.2f})"

        overall = (
            0.38 * sharp_norm
            + 0.18 * bright_norm
            + 0.22 * vis_score
            + 0.14 * occ_score
            + 0.08 * perspective
        )

        return QualityMetrics(
            sharpness=sharpness,
            brightness=brightness,
            visibility=vis_score,
            occlusion=occlusion,
            perspective=perspective,
            overall_score=overall,
            passed=reject_reason is None,
            reject_reason=reject_reason,
        )


class BestFrameSelector:
    """Stage 4 selector: rejects poor-quality frames and chooses best image quality."""

    def __init__(self, assessor: QualityAssessor | None = None) -> None:
        self.assessor = assessor or QualityAssessor()

    def select_best(self, candidates: list[CandidateFrame]) -> CandidateFrame | None:
        passing = [c for c in candidates if c.quality.passed]
        if not passing:
            return None
        return max(passing, key=lambda c: c.quality.overall_score)
