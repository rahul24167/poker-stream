from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.frame_buffer import FrameBuffer
from app.models import BoundingBox, BufferedFrame, CaptureState, VisibilityResult
from app.movement import MovementResult
from app.quality import QualityAssessor, QualityConfig
from app.state_machine import CaptureStateMachine, StateMachineConfig


def _sharp_card() -> np.ndarray:
    img = np.full((300, 400, 3), (40, 80, 40), dtype=np.uint8)
    cv2.rectangle(img, (100, 60), (260, 220), (240, 240, 240), -1)
    cv2.putText(img, "A", (120, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (15, 15, 15), 4)
    cv2.circle(img, (140, 165), 14, (15, 15, 15), -1)
    return img


def _blurry_card() -> np.ndarray:
    return cv2.GaussianBlur(_sharp_card(), (31, 31), 0)


def test_eight_state_lifecycle_one_event_per_peek_and_rearm() -> None:
    qa = QualityAssessor(QualityConfig(min_sharpness=20.0))
    sm = CaptureStateMachine(
        cfg=StateMachineConfig(
            visibility_timeout_ms=500,
            capture_burst_ms=200,
            min_capture_frames=2,
            cooldown_ms=1000,
            clear_frames_to_rearm=2,
            completed_hold_ms=100,
        ),
        assessor=qa,
    )
    buf = FrameBuffer(max_frames=20)
    card_img = _sharp_card()
    box = BoundingBox(x=100, y=60, width=160, height=160)

    vis_flag = {"visible": False}

    def vis_fn(_img: object) -> VisibilityResult:
        if vis_flag["visible"]:
            return VisibilityResult(card_visible=True, confidence=0.92, bounding_box=box)
        return VisibilityResult(card_visible=False, confidence=0.0)

    def push_step(now_ms: int, moving: bool, visible: bool):
        vis_flag["visible"] = visible
        bf = buf.push(card_img, now_ms)
        return sm.step(
            frame=bf,
            roi_bgr_fn=lambda f: f.image,
            movement=MovementResult(moving=moving, mad=6.0 if moving else 0.5, fg_ratio=0.1 if moving else 0.0),
            visibility_fn=vis_fn,
            now_ms=now_ms,
            recent_frames=buf.recent(10),
        )

    # 1. IDLE
    assert push_step(100, moving=False, visible=False).state == CaptureState.IDLE

    # 2. Hand movement over face-down cards -> VISIBILITY_CHECK without triggering API
    res = push_step(200, moving=True, visible=False)
    assert res.state == CaptureState.VISIBILITY_CHECK
    assert res.ready_to_submit is False

    # 3. Card becomes visible -> CAPTURING
    res = push_step(300, moving=True, visible=True)
    assert res.state == CaptureState.CAPTURING

    # 4. Burst completes at 550ms -> FRAME_SELECTION -> SUBMITTING
    res = push_step(550, moving=False, visible=True)
    assert res.state == CaptureState.SUBMITTING
    assert res.ready_to_submit is True
    assert res.selected_candidate is not None

    # 5. Finish submission -> COMPLETED -> COOLDOWN
    sm.finish_submission(600, success=True)
    assert sm.state == CaptureState.COMPLETED
    assert push_step(750, moving=False, visible=True).state == CaptureState.COOLDOWN

    # 6. Player keeps holding the same card past cooldown -> MUST NOT emit duplicate event
    for t in (1200, 1800, 2200):
        r = push_step(t, moving=False, visible=True)
        assert r.state == CaptureState.COOLDOWN
        assert r.ready_to_submit is False

    # 7. Player lays cards down (not visible for 2 ticks) -> re-arms IDLE
    assert push_step(2300, moving=False, visible=False).state == CaptureState.COOLDOWN
    assert push_step(2400, moving=False, visible=False).state == CaptureState.IDLE

    # 8. Player peeks again -> triggers a fresh event
    assert push_step(2500, moving=True, visible=True).state == CaptureState.CAPTURING
    r2 = push_step(2750, moving=False, visible=True)
    assert r2.ready_to_submit is True


def test_poor_quality_burst_is_rejected_and_not_submitted() -> None:
    qa = QualityAssessor(QualityConfig(min_sharpness=80.0))
    sm = CaptureStateMachine(
        cfg=StateMachineConfig(capture_burst_ms=100, min_capture_frames=2, cooldown_ms=500),
        assessor=qa,
    )
    blurry = _blurry_card()
    box = BoundingBox(x=100, y=60, width=160, height=160)

    def vis_fn(_img: object) -> VisibilityResult:
        return VisibilityResult(card_visible=True, confidence=0.95, bounding_box=box)

    sm.step(
        BufferedFrame(1, 100, "2026-12-15T22:30:00Z", blurry),
        lambda f: f.image,
        MovementResult(moving=True, mad=8.0, fg_ratio=0.1),
        vis_fn,
        100,
    )
    res = sm.step(
        BufferedFrame(2, 250, "2026-12-15T22:30:00Z", blurry),
        lambda f: f.image,
        MovementResult(moving=False, mad=0.5, fg_ratio=0.0),
        vis_fn,
        250,
    )
    assert res.ready_to_submit is False
    assert res.completed_event_status == "rejected_poor_quality"
    assert res.state == CaptureState.COOLDOWN
    assert sm.last_rejection_reason is not None and "blurred" in sm.last_rejection_reason
