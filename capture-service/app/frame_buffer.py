from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import threading
from typing import Any

from .models import BufferedFrame


def format_utc_iso(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


class FrameBuffer:
    """Thread-safe rolling buffer preserving recent timestamped frames."""

    def __init__(self, max_frames: int = 45) -> None:
        if max_frames < 1:
            raise ValueError("max_frames must be >= 1")
        self._buf: deque[BufferedFrame] = deque(maxlen=max_frames)
        self._lock = threading.Lock()
        self._next_id = 1

    def push(self, image: Any, timestamp_ms: int, copy: bool = True) -> BufferedFrame:
        stored = image.copy() if copy and hasattr(image, "copy") else image
        with self._lock:
            item = BufferedFrame(
                frame_id=self._next_id,
                timestamp_ms=int(timestamp_ms),
                iso_timestamp=format_utc_iso(int(timestamp_ms)),
                image=stored,
            )
            self._next_id += 1
            self._buf.append(item)
            return item

    def latest(self) -> BufferedFrame | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def since(self, start_ms: int, limit: int | None = None) -> list[BufferedFrame]:
        with self._lock:
            frames = [f for f in self._buf if f.timestamp_ms >= start_ms]
            if limit is not None and limit > 0:
                return frames[-limit:]
            return frames

    def recent(self, count: int) -> list[BufferedFrame]:
        if count <= 0:
            return []
        with self._lock:
            return list(self._buf)[-count:]

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
