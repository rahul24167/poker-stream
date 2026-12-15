from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class CaptureState(str, Enum):
    """Exact 8-state lifecycle preventing duplicate or low-quality submissions."""

    IDLE = "IDLE"
    MOVEMENT = "MOVEMENT"
    VISIBILITY_CHECK = "VISIBILITY_CHECK"
    CAPTURING = "CAPTURING"
    FRAME_SELECTION = "FRAME_SELECTION"
    SUBMITTING = "SUBMITTING"
    COMPLETED = "COMPLETED"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def to_dict(self) -> dict[str, int]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
        }


@dataclass(frozen=True)
class VisibilityResult:
    card_visible: bool
    confidence: float
    bounding_box: BoundingBox | None = None
    obstruction_ratio: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_visible": self.card_visible,
            "confidence": round(float(self.confidence), 4),
            "bounding_box": self.bounding_box.to_dict() if self.bounding_box else None,
            "obstruction_ratio": round(float(self.obstruction_ratio), 4),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class QualityMetrics:
    sharpness: float
    brightness: float
    visibility: float
    occlusion: float
    perspective: float
    overall_score: float
    passed: bool
    reject_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpness": round(self.sharpness, 2),
            "brightness": round(self.brightness, 2),
            "visibility": round(self.visibility, 4),
            "occlusion": round(self.occlusion, 4),
            "perspective": round(self.perspective, 4),
            "overall_score": round(self.overall_score, 4),
            "passed": self.passed,
            "reject_reason": self.reject_reason,
        }


@dataclass
class BufferedFrame:
    frame_id: int
    timestamp_ms: int
    iso_timestamp: str
    image: Any  # numpy.ndarray (BGR)


@dataclass
class CandidateFrame:
    frame: BufferedFrame
    visibility: VisibilityResult
    quality: QualityMetrics


@dataclass
class SeatConfig:
    table_id: str = "table_01"
    seat_id: str = "seat_01"
    camera_id: str = "camera_01"
    player_name: str = "Seat 1"
    device: str = "/dev/video2"
    width: int = 1280
    height: int = 720
    fps: int = 30
    manual_exposure: float | None = None
    autofocus: bool = False
    # Normalized [x0, y0, x1, y1] ROI for player's peel area; default focuses away from top ceiling clutter
    roi_norm: list[float] | None = field(default_factory=lambda: [0.15, 0.35, 0.85, 0.98])


@dataclass
class CaptureEventRecord:
    event_id: str
    table_id: str
    seat_id: str
    camera_id: str
    timestamp: str
    status: str
    card: str | None = None
    cards: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    quality: dict[str, Any] | None = None
    bounding_box: dict[str, int] | None = None
    full_image_path: str | None = None
    crop_image_path: str | None = None
    error: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "table_id": self.table_id,
            "seat_id": self.seat_id,
            "camera_id": self.camera_id,
            "timestamp": self.timestamp,
            "status": self.status,
            "card": self.card,
            "cards": self.cards,
            "confidence": round(float(self.confidence), 4),
            "quality": self.quality,
            "bounding_box": self.bounding_box,
            "full_image_path": self.full_image_path,
            "crop_image_path": self.crop_image_path,
            "error": self.error,
            "latency_ms": round(float(self.latency_ms), 2),
        }
