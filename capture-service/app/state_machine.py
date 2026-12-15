from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .models import BufferedFrame, CandidateFrame, CaptureState, VisibilityResult
from .movement import MovementResult
from .quality import BestFrameSelector, QualityAssessor


@dataclass(frozen=True)
class StateMachineConfig:
    visibility_timeout_ms: int = 1600
    capture_burst_ms: int = 500
    min_capture_frames: int = 3
    prebuffer_lookback_ms: int = 250
    cooldown_ms: int = 2500
    clear_frames_to_rearm: int = 3
    completed_hold_ms: int = 400


@dataclass
class StateTransitionResult:
    state: CaptureState
    selected_candidate: CandidateFrame | None = None
    ready_to_submit: bool = False
    completed_event_status: str | None = None


class CaptureStateMachine:
    """
    8-state event manager:
    IDLE -> MOVEMENT -> VISIBILITY_CHECK -> CAPTURING -> FRAME_SELECTION
         -> SUBMITTING -> COMPLETED -> COOLDOWN -> IDLE
    Guarantees one peeking action produces at most one event, rejects poor-quality
    frames, and does not re-emit while the player continues holding the same cards.
    """

    def __init__(
        self,
        cfg: StateMachineConfig | None = None,
        assessor: QualityAssessor | None = None,
        selector: BestFrameSelector | None = None,
    ) -> None:
        self.cfg = cfg or StateMachineConfig()
        self.assessor = assessor or QualityAssessor()
        self.selector = selector or BestFrameSelector(self.assessor)

        self.state: CaptureState = CaptureState.IDLE
        self._state_entered_ms: int = 0
        self._first_visible_ms: int = 0
        self._cooldown_started_ms: int = 0
        self._clear_streak: int = 0
        self._candidates: list[CandidateFrame] = []
        self._seen_frame_ids: set[int] = set()
        self.last_rejection_reason: str | None = None

    def reset(self) -> None:
        self.state = CaptureState.IDLE
        self._state_entered_ms = 0
        self._first_visible_ms = 0
        self._cooldown_started_ms = 0
        self._clear_streak = 0
        self._candidates.clear()
        self._seen_frame_ids.clear()
        self.last_rejection_reason = None

    def _enter(self, new_state: CaptureState, now_ms: int) -> None:
        self.state = new_state
        self._state_entered_ms = now_ms

    def step(
        self,
        frame: BufferedFrame,
        roi_bgr_fn: Callable[[BufferedFrame], object],
        movement: MovementResult,
        visibility_fn: Callable[[object], VisibilityResult],
        now_ms: int,
        recent_frames: list[BufferedFrame] | None = None,
    ) -> StateTransitionResult:
        """
        Advance state machine by one acquisition tick.
        When returning `ready_to_submit=True`, the machine sits in SUBMITTING and the
        caller should run the external API call and then call `finish_submission()`.
        """
        if self.state == CaptureState.IDLE:
            if movement.moving:
                self._enter(CaptureState.MOVEMENT, now_ms)
            else:
                # Also catch ultra-slow subtle lifts that expose a card without high MAD
                vis = visibility_fn(roi_bgr_fn(frame))
                if vis.card_visible:
                    self._start_capturing(frame, vis, roi_bgr_fn, visibility_fn, now_ms, recent_frames)
                return StateTransitionResult(state=self.state)

        if self.state == CaptureState.MOVEMENT:
            self._enter(CaptureState.VISIBILITY_CHECK, now_ms)
            # Fall through immediately to inspect current frame

        if self.state == CaptureState.VISIBILITY_CHECK:
            vis = visibility_fn(roi_bgr_fn(frame))
            if vis.card_visible:
                self._start_capturing(frame, vis, roi_bgr_fn, visibility_fn, now_ms, recent_frames)
                return StateTransitionResult(state=self.state)

            if not movement.moving and (now_ms - self._state_entered_ms >= self.cfg.visibility_timeout_ms):
                self._enter(CaptureState.IDLE, now_ms)
            elif now_ms - self._state_entered_ms >= self.cfg.visibility_timeout_ms * 2:
                self._enter(CaptureState.IDLE, now_ms)
            return StateTransitionResult(state=self.state)

        if self.state == CaptureState.CAPTURING:
            vis = visibility_fn(roi_bgr_fn(frame))
            if vis.card_visible:
                self._add_candidate(frame, roi_bgr_fn(frame), vis)

            elapsed = now_ms - self._first_visible_ms
            quick_lowered = (not vis.card_visible) and len(self._candidates) >= min(2, self.cfg.min_capture_frames)
            burst_done = elapsed >= self.cfg.capture_burst_ms and len(self._candidates) >= self.cfg.min_capture_frames
            timed_out = elapsed >= self.cfg.capture_burst_ms * 2

            if quick_lowered or burst_done or timed_out:
                self._enter(CaptureState.FRAME_SELECTION, now_ms)
                return self._select_frame(now_ms)

            return StateTransitionResult(state=self.state)

        if self.state == CaptureState.FRAME_SELECTION:
            return self._select_frame(now_ms)

        if self.state == CaptureState.SUBMITTING:
            # Waiting for async/worker submission completion via finish_submission()
            return StateTransitionResult(state=self.state)

        if self.state == CaptureState.COMPLETED:
            if now_ms - self._state_entered_ms >= self.cfg.completed_hold_ms:
                self._enter(CaptureState.COOLDOWN, now_ms)
                self._cooldown_started_ms = now_ms
                self._clear_streak = 0
            return StateTransitionResult(state=self.state)

        if self.state == CaptureState.COOLDOWN:
            vis = visibility_fn(roi_bgr_fn(frame))
            if not vis.card_visible:
                self._clear_streak += 1
            else:
                self._clear_streak = 0

            # Never re-emit while the player continues holding the card; re-arm once cleared + cooldown
            if (
                now_ms - self._cooldown_started_ms >= self.cfg.cooldown_ms
                and self._clear_streak >= self.cfg.clear_frames_to_rearm
            ):
                self._enter(CaptureState.IDLE, now_ms)
            return StateTransitionResult(state=self.state)

        return StateTransitionResult(state=self.state)

    def finish_submission(self, now_ms: int, success: bool) -> None:
        """Transition from SUBMITTING -> COMPLETED -> COOLDOWN (or COOLDOWN on failure)."""
        self._candidates.clear()
        self._seen_frame_ids.clear()
        if success:
            self._enter(CaptureState.COMPLETED, now_ms)
        else:
            self._enter(CaptureState.COOLDOWN, now_ms)
            self._cooldown_started_ms = now_ms
            self._clear_streak = 0

    def _start_capturing(
        self,
        trigger_frame: BufferedFrame,
        trigger_vis: VisibilityResult,
        roi_bgr_fn: Callable[[BufferedFrame], object],
        visibility_fn: Callable[[object], VisibilityResult],
        now_ms: int,
        recent_frames: list[BufferedFrame] | None,
    ) -> None:
        self._candidates.clear()
        self._seen_frame_ids.clear()
        self.last_rejection_reason = None
        self._first_visible_ms = now_ms
        self._enter(CaptureState.CAPTURING, now_ms)

        # Pull pre-trigger rolling buffer frames so early sharp frames are never lost
        if recent_frames:
            lookback_start = trigger_frame.timestamp_ms - self.cfg.prebuffer_lookback_ms
            for bf in recent_frames:
                if bf.timestamp_ms >= lookback_start and bf.frame_id != trigger_frame.frame_id:
                    roi = roi_bgr_fn(bf)
                    vis = visibility_fn(roi)
                    if vis.card_visible:
                        self._add_candidate(bf, roi, vis)

        self._add_candidate(trigger_frame, roi_bgr_fn(trigger_frame), trigger_vis)

    def _add_candidate(
        self, frame: BufferedFrame, roi_bgr: object, vis: VisibilityResult
    ) -> None:
        if frame.frame_id in self._seen_frame_ids:
            return
        self._seen_frame_ids.add(frame.frame_id)
        quality = self.assessor.assess(roi_bgr, vis)  # type: ignore[arg-type]
        self._candidates.append(CandidateFrame(frame=frame, visibility=vis, quality=quality))

    def _select_frame(self, now_ms: int) -> StateTransitionResult:
        best = self.selector.select_best(self._candidates)
        if best is None:
            reasons = [c.quality.reject_reason for c in self._candidates if c.quality.reject_reason]
            self.last_rejection_reason = reasons[0] if reasons else "no_passing_frames"
            self._candidates.clear()
            self._seen_frame_ids.clear()
            self._enter(CaptureState.COOLDOWN, now_ms)
            self._cooldown_started_ms = now_ms
            self._clear_streak = 0
            return StateTransitionResult(
                state=self.state,
                selected_candidate=None,
                ready_to_submit=False,
                completed_event_status="rejected_poor_quality",
            )

        self._enter(CaptureState.SUBMITTING, now_ms)
        return StateTransitionResult(
            state=self.state,
            selected_candidate=best,
            ready_to_submit=True,
        )
