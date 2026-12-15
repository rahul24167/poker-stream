from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import uvicorn

from .models import SeatConfig
from .server import CaptureServiceManager, create_capture_app


def _first_existing(candidates: list[str], fallback: str) -> str:
    for p in candidates:
        if Path(p).exists():
            return p
    return fallback


def default_dual_lenovo_seats() -> list[SeatConfig]:
    """
    Default two-camera seat mapping using stable Linux V4L2 by-path links
    (falling back to /dev/video2 and /dev/video4).
    """
    cam1 = _first_existing(
        [
            "/dev/v4l/by-path/pci-0000:05:00.4-usb-0:1:1.0-video-index0",
            "/dev/v4l/by-path/pci-0000:05:00.4-usb-0:2:1.0-video-index0",
        ],
        "/dev/video2",
    )
    cam2 = _first_existing(
        [
            "/dev/v4l/by-path/pci-0000:05:00.3-usb-0:2:1.0-video-index0",
            "/dev/v4l/by-path/pci-0000:05:00.3-usb-0:1:1.0-video-index0",
        ],
        "/dev/video4",
    )
    return [
        SeatConfig(
            table_id="table_01",
            seat_id="seat_01",
            camera_id="camera_01",
            player_name="Seat 1 (Hero)",
            device=cam1,
        ),
        SeatConfig(
            table_id="table_01",
            seat_id="seat_02",
            camera_id="camera_02",
            player_name="Seat 2",
            device=cam2,
        ),
    ]


def load_seats_from_config(config_path: str | None) -> list[SeatConfig]:
    if not config_path:
        return default_dual_lenovo_seats()
    data: dict[str, Any] = json.loads(Path(config_path).read_text())
    seats: list[SeatConfig] = []
    for raw in data.get("seats", []):
        seats.append(SeatConfig(**raw))
    return seats or default_dual_lenovo_seats()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-camera poker card image capture service")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON seat configuration")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument(
        "--recognition-url",
        type=str,
        default="http://127.0.0.1:3000/api/recognition/events",
    )
    parser.add_argument("--yolo-onnx", type=str, default=None, help="Optional YOLO ONNX path")
    parser.add_argument(
        "--archive-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "captures"),
    )
    args = parser.parse_args()

    seats = load_seats_from_config(args.config)
    manager = CaptureServiceManager(
        seats=seats,
        recognition_url=args.recognition_url,
        yolo_onnx_path=args.yolo_onnx,
        archive_dir=args.archive_dir,
    )
    app = create_capture_app(manager, start_workers=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
