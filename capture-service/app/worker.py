from __future__ import annotations

from collections import deque
import threading
import time
import uuid
from typing import Any

import cv2
import numpy as np

from .acquisition import VideoAcquisition, compute_roi_box
from .client import RecognitionApiClient
from .cropper import CardCropper
from .frame_buffer import FrameBuffer
from .models import BufferedFrame, CandidateFrame, CaptureEventRecord, CaptureState, SeatConfig, VisibilityResult
from .movement import CardMovementDetector, MovementResult
from .state_machine import CaptureStateMachine, StateMachineConfig
from .visibility import OpenCvCardVisibilityDetector, VisibilityDetector


class CameraWorker:
    """
    Independent camera acquisition & capture worker thread for one player seat.
    Orchestrates Stages 1..6 using the 8-state CaptureStateMachine.
    """

    def __init__(
        self,
        seat: SeatConfig,
        recognition_client: RecognitionApiClient,
        visibility_detector: VisibilityDetector | None = None,
        movement_detector: CardMovementDetector | None = None,
        state_machine: CaptureStateMachine | None = None,
        cropper: CardCropper | None = None,
        buffer_frames: int = 45,
        on_event: Any = None,
    ) -> None:
        self.seat = seat
        self.client = recognition_client
        self.visibility_detector = visibility_detector or OpenCvCardVisibilityDetector()
        self.movement_detector = movement_detector or CardMovementDetector()
        self.state_machine = state_machine or CaptureStateMachine(StateMachineConfig())
        self.cropper = cropper or CardCropper()
        self.frame_buffer = FrameBuffer(max_frames=buffer_frames)
        self.on_event = on_event

        self._acq = VideoAcquisition(seat)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._submit_thread: threading.Thread | None = None

        self.camera_connected = False
        self.fps = 0.0
        self.last_error: str | None = None
        self.last_movement = MovementResult(moving=False, mad=0.0, fg_ratio=0.0)
        self.last_visibility = VisibilityResult(card_visible=False, confidence=0.0, reason="idle")
        self.latest_preview_jpeg: bytes | None = None
        self.latest_event: CaptureEventRecord | None = None
        self.recent_events: deque[CaptureEventRecord] = deque(maxlen=25)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"cam-{self.seat.seat_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._submit_thread is not None:
            self._submit_thread.join(timeout=3.0)
            self._submit_thread = None
        self._acq.close()
        self.camera_connected = False

    def reset_state(self) -> None:
        with self._lock:
            self.state_machine.reset()
            self.movement_detector.reset()
            self.last_error = None

    def set_roi(self, roi_norm: list[float] | None) -> None:
        with self._lock:
            self.seat.roi_norm = list(roi_norm) if roi_norm is not None else None
            self.state_machine.reset()
            self.movement_detector.reset()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "table_id": self.seat.table_id,
                "seat_id": self.seat.seat_id,
                "camera_id": self.seat.camera_id,
                "player_name": self.seat.player_name,
                "device": self.seat.device,
                "roi_norm": self.seat.roi_norm,
                "camera_connected": self.camera_connected,
                "fps": round(self.fps, 1),
                "buffer_size": len(self.frame_buffer),
                "state": self.state_machine.state.value,
                "movement": {
                    "moving": self.last_movement.moving,
                    "mad": round(self.last_movement.mad, 2),
                    "fg_ratio": round(self.last_movement.fg_ratio, 4),
                },
                "visibility": self.last_visibility.to_dict(),
                "last_rejection_reason": self.state_machine.last_rejection_reason,
                "last_error": self.last_error,
                "latest_event": self.latest_event.to_dict() if self.latest_event else None,
            }

    def _run_loop(self) -> None:
        last_tick = time.monotonic()
        last_preview_ms = 0

        while not self._stop_event.is_set():
            if not self._acq.is_opened():
                if not self._acq.open():
                    self.camera_connected = False
                    self.last_error = f"Unable to open camera {self.seat.device}"
                    time.sleep(1.5)
                    continue
                self.camera_connected = True
                self.last_error = None

            ok, frame_bgr = self._acq.read()
            if not ok or frame_bgr is None:
                self.camera_connected = False
                self.last_error = f"Camera read failed on {self.seat.device}"
                self._acq.close()
                time.sleep(0.5)
                continue

            now_mono = time.monotonic()
            dt = now_mono - last_tick
            last_tick = now_mono
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0.0 else self.fps * 0.85 + inst * 0.15

            now_ms = int(time.time() * 1000)
            buffered = self.frame_buffer.push(frame_bgr, now_ms)

            with self._lock:
                roi_norm = list(self.seat.roi_norm) if self.seat.roi_norm else None

            h, w = frame_bgr.shape[:2]
            rx, ry, rw, rh = compute_roi_box(w, h, roi_norm)

            def extract_roi(bf: BufferedFrame) -> np.ndarray:
                fh, fw = bf.image.shape[:2]
                x, y, cw, ch = compute_roi_box(fw, fh, roi_norm)
                return bf.image[y : y + ch, x : x + cw]

            roi_bgr = frame_bgr[ry : ry + rh, rx : rx + rw]

            with self._lock:
                mov = self.movement_detector.update(roi_bgr)
                self.last_movement = mov

                # Track visibility for dashboard telemetry & state transitions
                vis_cache: dict[int, VisibilityResult] = {}

                def check_vis(img: Any) -> VisibilityResult:
                    if isinstance(img, np.ndarray) and id(img) in vis_cache:
                        return vis_cache[id(img)]
                    res = self.visibility_detector.detect(img)
                    if isinstance(img, np.ndarray):
                        vis_cache[id(img)] = res
                    return res

                recent = self.frame_buffer.recent(15)
                step_res = self.state_machine.step(
                    frame=buffered,
                    roi_bgr_fn=extract_roi,
                    movement=mov,
                    visibility_fn=check_vis,
                    now_ms=now_ms,
                    recent_frames=recent,
                )
                if id(roi_bgr) in vis_cache:
                    self.last_visibility = vis_cache[id(roi_bgr)]
                elif self.state_machine.state == CaptureState.IDLE:
                    self.last_visibility = VisibilityResult(
                        card_visible=False, confidence=0.0, reason="monitoring"
                    )

                if step_res.completed_event_status == "rejected_poor_quality":
                    rec = CaptureEventRecord(
                        event_id=f"evt_{uuid.uuid4().hex[:8]}",
                        table_id=self.seat.table_id,
                        seat_id=self.seat.seat_id,
                        camera_id=self.seat.camera_id,
                        timestamp=buffered.iso_timestamp,
                        status="rejected_poor_quality",
                        error=self.state_machine.last_rejection_reason,
                    )
                    self.latest_event = rec
                    self.recent_events.appendleft(rec)

                if step_res.ready_to_submit and step_res.selected_candidate is not None:
                    self._launch_submission(step_res.selected_candidate, (rx, ry))

            # Update annotated JPEG preview at ~8 fps
            if now_ms - last_preview_ms >= 125:
                last_preview_ms = now_ms
                self._render_preview(frame_bgr, (rx, ry, rw, rh))

    def _launch_submission(self, candidate: CandidateFrame, roi_offset: tuple[int, int]) -> None:
        event_id = f"evt_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        def worker() -> None:
            t0 = time.perf_counter()
            full_bgr = candidate.frame.image
            box = candidate.visibility.bounding_box
            assert box is not None
            crop_bgr, padded_box = self.cropper.crop_card_region(full_bgr, roi_offset, box)
            data_url, crop_bytes = self.cropper.encode_image_data_url(crop_bgr)

            rec = CaptureEventRecord(
                event_id=event_id,
                table_id=self.seat.table_id,
                seat_id=self.seat.seat_id,
                camera_id=self.seat.camera_id,
                timestamp=candidate.frame.iso_timestamp,
                status="submitting",
                quality=candidate.quality.to_dict(),
                bounding_box=padded_box.to_dict(),
            )
            full_path, crop_path = self.cropper.save_debug_pair(
                event_id,
                full_bgr,
                crop_bytes,
                {
                    "event_id": event_id,
                    "table_id": self.seat.table_id,
                    "seat_id": self.seat.seat_id,
                    "camera_id": self.seat.camera_id,
                    "timestamp": candidate.frame.iso_timestamp,
                    "visibility": candidate.visibility.to_dict(),
                    "quality": candidate.quality.to_dict(),
                    "padded_box": padded_box.to_dict(),
                },
            )
            rec.full_image_path = full_path
            rec.crop_image_path = crop_path

            resp = self.client.submit_event(
                event_id=event_id,
                table_id=self.seat.table_id,
                seat_id=self.seat.seat_id,
                camera_id=self.seat.camera_id,
                timestamp=candidate.frame.iso_timestamp,
                image_data_url=data_url,
                player_name=self.seat.player_name,
            )

            rec.latency_ms = (time.perf_counter() - t0) * 1000.0
            rec.status = resp.status
            rec.card = resp.card
            rec.cards = resp.cards
            rec.confidence = resp.confidence
            rec.error = resp.error

            with self._lock:
                self.latest_event = rec
                self.recent_events.appendleft(rec)
                if resp.status == "error":
                    self.last_error = resp.error
                else:
                    self.last_error = None
                self.state_machine.finish_submission(
                    int(time.time() * 1000), success=(resp.status != "error")
                )
            if self.on_event is not None:
                self.on_event(rec)

        self._submit_thread = threading.Thread(
            target=worker, name=f"submit-{event_id}", daemon=True
        )
        self._submit_thread.start()

    def _render_preview(self, frame_bgr: np.ndarray, roi_box: tuple[int, int, int, int]) -> None:
        vis_img = frame_bgr.copy()
        rx, ry, rw, rh = roi_box
        cv2.rectangle(vis_img, (rx, ry), (rx + rw, ry + rh), (248, 189, 56), 2)

        with self._lock:
            st = self.state_machine.state.value
            vis = self.last_visibility
            latest = self.latest_event

        if vis.card_visible and vis.bounding_box is not None:
            bx = rx + vis.bounding_box.x
            by = ry + vis.bounding_box.y
            cv2.rectangle(
                vis_img,
                (bx, by),
                (bx + vis.bounding_box.width, by + vis.bounding_box.height),
                (80, 222, 74),
                3,
            )

        hud = f"{self.seat.seat_id} | {st} | MAD {self.last_movement.mad:.1f}"
        if latest and latest.card:
            hud += f" | {latest.card}"
        cv2.rectangle(vis_img, (10, 10), (min(vis_img.shape[1] - 10, 24 + len(hud) * 10), 42), (12, 16, 23), -1)
        cv2.putText(vis_img, hud, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (96, 230, 150), 2)

        # Resize preview slightly for low-overhead browser polling
        ph, pw = vis_img.shape[:2]
        if pw > 720:
            scale = 720.0 / pw
            vis_img = cv2.resize(vis_img, (720, int(round(ph * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", vis_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            self.latest_preview_jpeg = buf.tobytes()
