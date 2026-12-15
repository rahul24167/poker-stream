from __future__ import annotations

from pathlib import Path
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.models import SeatConfig
from app.server import CaptureServiceManager, create_capture_app


def test_capture_service_api_multi_seat_management(tmp_path: Path) -> None:
    seats = [
        SeatConfig(seat_id="seat_01", camera_id="camera_01", player_name="Hero", device="/dev/video2"),
        SeatConfig(seat_id="seat_02", camera_id="camera_02", player_name="Villain", device="/dev/video4"),
    ]
    manager = CaptureServiceManager(seats=seats, archive_dir=tmp_path)
    app = create_capture_app(manager, start_workers=False)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert len(h.json()["seats"]) == 2

        roi_resp = client.post("/seats/seat_02/roi", json={"roi_norm": [0.2, 0.4, 0.8, 0.95]})
        assert roi_resp.status_code == 200
        assert roi_resp.json()["roi_norm"] == [0.2, 0.4, 0.8, 0.95]

        rst_resp = client.post("/seats/seat_01/reset")
        assert rst_resp.status_code == 200
        assert rst_resp.json()["state"] == "IDLE"

        evts = client.get("/events")
        assert evts.status_code == 200
        assert evts.json() == []
