from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.cropper import CardCropper
from app.models import BoundingBox, BufferedFrame, CandidateFrame, VisibilityResult
from app.quality import BestFrameSelector, QualityAssessor, QualityConfig


def _make_card_roi(blur_ksize: int = 0, dark: bool = False, occlude_frac: float = 0.0) -> np.ndarray:
    img = np.full((360, 640, 3), (45, 95, 45), dtype=np.uint8)
    card_val = 28 if dark else 235
    cv2.rectangle(img, (180, 90), (420, 290), (card_val, card_val, card_val), -1)
    cv2.putText(img, "10", (200, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 200), 4)
    cv2.circle(img, (235, 195), 14, (20, 20, 200), -1)
    if occlude_frac > 0.0:
        occ_h = int(200 * min(1.0, occlude_frac))
        cv2.rectangle(img, (180, 90), (420, 90 + occ_h), (25, 25, 25), -1)
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 0)
    return img


def test_quality_assessor_rejects_blur_dark_and_occlusion() -> None:
    qa = QualityAssessor(QualityConfig(min_sharpness=30.0, min_brightness=55.0, max_occlusion=0.5))
    box = BoundingBox(x=180, y=90, width=240, height=200)

    sharp = _make_card_roi()
    q_sharp = qa.assess(sharp, VisibilityResult(card_visible=True, confidence=0.9, bounding_box=box))
    assert q_sharp.passed is True
    assert q_sharp.sharpness >= 30.0

    blurred = _make_card_roi(blur_ksize=25)
    q_blur = qa.assess(blurred, VisibilityResult(card_visible=True, confidence=0.98, bounding_box=box))
    assert q_blur.passed is False
    assert q_blur.reject_reason is not None and "blurred" in q_blur.reject_reason

    dark = _make_card_roi(dark=True)
    q_dark = qa.assess(dark, VisibilityResult(card_visible=True, confidence=0.95, bounding_box=box))
    assert q_dark.passed is False
    assert q_dark.reject_reason is not None and "poor_lighting" in q_dark.reject_reason

    occluded = _make_card_roi()
    q_occ = qa.assess(
        occluded,
        VisibilityResult(card_visible=True, confidence=0.95, bounding_box=box, obstruction_ratio=0.72),
    )
    assert q_occ.passed is False
    assert q_occ.reject_reason is not None and "excessive_occlusion" in q_occ.reject_reason


def test_best_frame_selector_prefers_quality_over_detection_confidence() -> None:
    qa = QualityAssessor(QualityConfig(min_sharpness=20.0))
    sel = BestFrameSelector(qa)
    box = BoundingBox(x=180, y=90, width=240, height=200)

    # Frame 1: higher detector confidence (0.99), but slight blur & higher occlusion
    img_worse = _make_card_roi(blur_ksize=5)
    vis_worse = VisibilityResult(card_visible=True, confidence=0.99, bounding_box=box, obstruction_ratio=0.35)
    q_worse = qa.assess(img_worse, vis_worse)

    # Frame 2: slightly lower detector confidence (0.82), but crisp and unobstructed
    img_best = _make_card_roi()
    vis_best = VisibilityResult(card_visible=True, confidence=0.82, bounding_box=box, obstruction_ratio=0.0)
    q_best = qa.assess(img_best, vis_best)

    assert q_best.overall_score > q_worse.overall_score
    chosen = sel.select_best(
        [
            CandidateFrame(BufferedFrame(1, 100, "2026-12-15T22:30:00Z", img_worse), vis_worse, q_worse),
            CandidateFrame(BufferedFrame(2, 130, "2026-12-15T22:30:00Z", img_best), vis_best, q_best),
        ]
    )
    assert chosen is not None
    assert chosen.frame.frame_id == 2


def test_cropper_pads_safely_and_archives_both_full_and_crop(tmp_path: Path) -> None:
    full = _make_card_roi()
    cropper = CardCropper(archive_dir=tmp_path)
    crop_img, padded_box = cropper.crop_card_region(
        full,
        roi_offset=(0, 0),
        card_box_in_roi=BoundingBox(x=180, y=90, width=100, height=120),
    )
    assert padded_box.width > 100
    assert padded_box.height > 120
    assert crop_img.shape[:2] == (padded_box.height, padded_box.width)

    data_url, raw_bytes = cropper.encode_image_data_url(crop_img)
    assert data_url.startswith("data:image/jpeg;base64,")

    full_path, crop_path = cropper.save_debug_pair(
        "evt_test_01", full, raw_bytes, {"event_id": "evt_test_01"}
    )
    assert full_path is not None and Path(full_path).is_file()
    assert crop_path is not None and Path(crop_path).is_file()
    assert json.loads((tmp_path / "evt_test_01" / "meta.json").read_text())["event_id"] == "evt_test_01"
