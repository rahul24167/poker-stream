from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .client import RecognitionApiClient
from .cropper import CardCropper
from .models import CaptureEventRecord, SeatConfig
from .visibility import OpenCvCardVisibilityDetector, VisibilityDetector, YoloOnnxVisibilityDetector
from .worker import CameraWorker


class RoiPatch(BaseModel):
    roi_norm: list[float] | None


class CaptureServiceManager:
    """Coordinates multiple simultaneous seat CameraWorkers."""

    def __init__(
        self,
        seats: list[SeatConfig],
        recognition_url: str = "http://127.0.0.1:3000/api/recognition/events",
        yolo_onnx_path: str | None = None,
        archive_dir: str | Path = "captures",
        publish_to_overlay: bool = True,
    ) -> None:
        self.seats = seats
        self.recognition_url = recognition_url
        self.yolo_onnx_path = yolo_onnx_path
        self.archive_dir = Path(archive_dir)
        self.publish_to_overlay = publish_to_overlay
        self.workers: dict[str, CameraWorker] = {}
        self.global_events: list[dict[str, Any]] = []
        self._sync_client = RecognitionApiClient(
            endpoint_url=recognition_url,
            publish_to_overlay=publish_to_overlay,
        )
        self._sync_stop = threading.Event()
        self._sync_thread: threading.Thread | None = None

        for seat in seats:
            vis = self._build_visibility_detector()
            client = RecognitionApiClient(
                endpoint_url=recognition_url,
                publish_to_overlay=publish_to_overlay,
            )
            cropper = CardCropper(archive_dir=self.archive_dir)
            worker = CameraWorker(
                seat=seat,
                recognition_client=client,
                visibility_detector=vis,
                cropper=cropper,
                on_event=self._record_event,
            )
            self.workers[seat.seat_id] = worker

    def _build_visibility_detector(self) -> VisibilityDetector:
        if self.yolo_onnx_path and Path(self.yolo_onnx_path).exists():
            return YoloOnnxVisibilityDetector(self.yolo_onnx_path)
        return OpenCvCardVisibilityDetector()

    def _record_event(self, record: CaptureEventRecord) -> None:
        self.global_events.insert(0, record.to_dict())
        del self.global_events[100:]

    def start_all(self) -> None:
        for w in self.workers.values():
            w.start()
        if self.publish_to_overlay and (self._sync_thread is None or not self._sync_thread.is_alive()):
            self._sync_stop.clear()
            self._sync_thread = threading.Thread(
                target=self._overlay_seat_sync_loop, name="overlay-seat-sync", daemon=True
            )
            self._sync_thread.start()

    def stop_all(self) -> None:
        self._sync_stop.set()
        if self._sync_thread is not None:
            self._sync_thread.join(timeout=2.0)
            self._sync_thread = None
        for w in self.workers.values():
            w.stop()

    def _overlay_seat_sync_loop(self) -> None:
        while not self._sync_stop.is_set():
            payload = [
                {
                    "seat_id": w.seat.seat_id,
                    "camera_id": w.seat.camera_id,
                    "player_name": w.seat.player_name,
                    "camera_connected": w.camera_connected,
                }
                for w in self.workers.values()
            ]
            self._sync_client.sync_overlay_seats(payload)
            self._sync_stop.wait(2.0)


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Card Image Capture Service</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0b101b; color:#e2e8f0; margin:0; padding:18px; }
  h1 { margin:0 0 6px; font-size:20px; }
  .sub { color:#94a3b8; font-size:13px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap:16px; }
  .card { background:#131b2b; border:1px solid #24314a; border-radius:10px; padding:12px; }
  .head { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
  .pill { padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; color:#93c5fd; }
  .pill.CAPTURING, .pill.VISIBILITY_CHECK { background:#451a03; color:#fbbf24; }
  .pill.COMPLETED, .pill.SUBMITTING { background:#052e16; color:#4ade80; }
  .pill.COOLDOWN { background:#1e1b4b; color:#c4b5fd; }
  img.preview { width:100%; border-radius:8px; background:#000; min-height:220px; object-fit:contain; }
  .meta { font-size:12px; color:#cbd5e1; margin-top:8px; line-height:1.5; }
  .btn { background:#2563eb; color:#fff; border:none; border-radius:6px; padding:5px 10px; cursor:pointer; font-size:12px; }
  .btn.sec { background:#334155; }
  .events { margin-top:18px; background:#131b2b; border:1px solid #24314a; border-radius:10px; padding:12px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #1e293b; }
  a { color:#60a5fa; }
</style>
</head>
<body>
  <h1>Card Image Capture Service (Multi-Camera)</h1>
  <div class="sub">8-State Pipeline: IDLE → MOVEMENT → VISIBILITY_CHECK → CAPTURING → FRAME_SELECTION → SUBMITTING → COMPLETED → COOLDOWN</div>
  <div id="seatsGrid" class="grid"></div>
  <div class="events">
    <h2 style="margin:0 0 8px;font-size:15px;">Recent Capture Events</h2>
    <table>
      <thead><tr><th>Event</th><th>Seat / Cam</th><th>Status</th><th>Card</th><th>Quality (Sharp / Bright / Occ)</th><th>Artifacts</th></tr></thead>
      <tbody id="eventsBody"></tbody>
    </table>
  </div>
<script>
async function resetSeat(seatId) {
  await fetch(`/seats/${seatId}/reset`, { method: 'POST' });
  refresh();
}
async function refresh() {
  const [sRes, eRes] = await Promise.all([fetch('/seats'), fetch('/events')]);
  const seats = await sRes.json();
  const events = await eRes.json();
  const grid = document.getElementById('seatsGrid');
  grid.innerHTML = '';
  for (const s of seats) {
    const div = document.createElement('div');
    div.className = 'card';
    const latest = s.latest_event;
    const cardText = latest?.card ? `Last Card: <b>${latest.card}</b> (${Math.round((latest.confidence||0)*100)}%)` : (latest?.status || 'Waiting for lift');
    div.innerHTML = `
      <div class="head">
        <div><b>${s.player_name}</b> <span style="color:#94a3b8">(${s.seat_id} · ${s.device})</span></div>
        <div>
          <span class="pill ${s.state}">${s.state}</span>
          <button class="btn sec" onclick="resetSeat('${s.seat_id}')">Reset</button>
        </div>
      </div>
      <img class="preview" src="/seats/${s.seat_id}/preview.jpg?t=${Date.now()}" alt="${s.seat_id}" />
      <div class="meta">
        Connected: ${s.camera_connected} · ${s.fps} FPS · Buffer: ${s.buffer_size} frames · MAD: ${s.movement.mad} · Card Visible: ${s.visibility.card_visible} (${Math.round(s.visibility.confidence*100)}%)<br/>
        ${cardText} ${s.last_rejection_reason ? `· <span style="color:#fca5a5">Rejected: ${s.last_rejection_reason}</span>` : ''}
      </div>
    `;
    grid.appendChild(div);
  }
  const tbody = document.getElementById('eventsBody');
  tbody.innerHTML = events.slice(0, 15).map(ev => {
    const q = ev.quality ? `${ev.quality.sharpness} / ${ev.quality.brightness} / ${Math.round(ev.quality.occlusion*100)}%` : '--';
    const links = ev.crop_image_path ? `<a href="/events/${ev.event_id}/crop.jpg" target="_blank">Crop</a> · <a href="/events/${ev.event_id}/full.jpg" target="_blank">Full</a>` : (ev.error || '--');
    return `<tr><td>${ev.event_id}</td><td>${ev.seat_id} (${ev.camera_id})</td><td>${ev.status}</td><td><b>${ev.card || '--'}</b></td><td>${q}</td><td>${links}</td></tr>`;
  }).join('');
}
refresh();
setInterval(refresh, 750);
</script>
</body>
</html>"""


def create_capture_app(
    manager: CaptureServiceManager,
    start_workers: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_workers:
            manager.start_all()
        try:
            yield
        finally:
            if start_workers:
                manager.stop_all()

    app = FastAPI(title="Card Image Capture Service", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_HTML

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "recognition_url": manager.recognition_url,
            "seats": [w.status() for w in manager.workers.values()],
        }

    @app.get("/seats")
    def list_seats() -> list[dict[str, Any]]:
        return [w.status() for w in manager.workers.values()]

    @app.post("/seats/{seat_id}/reset")
    def reset_seat(seat_id: str) -> dict[str, Any]:
        worker = manager.workers.get(seat_id)
        if not worker:
            raise HTTPException(status_code=404, detail=f"Unknown seat_id: {seat_id}")
        worker.reset_state()
        return worker.status()

    @app.post("/seats/{seat_id}/roi")
    def update_seat_roi(seat_id: str, body: RoiPatch) -> dict[str, Any]:
        worker = manager.workers.get(seat_id)
        if not worker:
            raise HTTPException(status_code=404, detail=f"Unknown seat_id: {seat_id}")
        if body.roi_norm is not None and len(body.roi_norm) != 4:
            raise HTTPException(status_code=400, detail="roi_norm must be [x0, y0, x1, y1] or null")
        worker.set_roi(body.roi_norm)
        return worker.status()

    @app.get("/seats/{seat_id}/preview.jpg")
    def seat_preview(seat_id: str) -> Response:
        worker = manager.workers.get(seat_id)
        if not worker:
            raise HTTPException(status_code=404, detail=f"Unknown seat_id: {seat_id}")
        if not worker.latest_preview_jpeg:
            raise HTTPException(status_code=503, detail="Preview frame not ready yet")
        return Response(content=worker.latest_preview_jpeg, media_type="image/jpeg")

    @app.get("/events")
    def list_events() -> list[dict[str, Any]]:
        return manager.global_events

    @app.get("/events/{event_id}/crop.jpg")
    def event_crop(event_id: str) -> FileResponse:
        path = manager.archive_dir / event_id / "crop.jpg"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Crop image not found")
        return FileResponse(str(path), media_type="image/jpeg")

    @app.get("/events/{event_id}/full.jpg")
    def event_full(event_id: str) -> FileResponse:
        path = manager.archive_dir / event_id / "full.jpg"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Full image not found")
        return FileResponse(str(path), media_type="image/jpeg")

    return app
