from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urljoin

import requests


@dataclass
class RecognitionServiceResponse:
    event_id: str
    status: str
    card: str | None
    cards: list[dict[str, Any]]
    confidence: float
    error: str | None = None


class RecognitionApiClient:
    """
    Stage 6 HTTP client sending clean event payloads to the external card
    identification service (decoupled from image acquisition).
    """

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:3000/api/recognition/events",
        timeout_sec: float = 185.0,
        max_retries: int = 1,
        publish_to_overlay: bool = True,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.publish_to_overlay = publish_to_overlay

    def submit_event(
        self,
        event_id: str,
        table_id: str,
        seat_id: str,
        camera_id: str,
        timestamp: str,
        image_data_url: str,
        player_name: str | None = None,
    ) -> RecognitionServiceResponse:
        payload: dict[str, Any] = {
            "event_id": event_id,
            "table_id": table_id,
            "seat_id": seat_id,
            "camera_id": camera_id,
            "timestamp": timestamp,
            "image": image_data_url,
            "publishToOverlay": self.publish_to_overlay,
        }
        if player_name:
            payload["playerName"] = player_name

        last_err: str = "unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    self.endpoint_url,
                    json=payload,
                    timeout=self.timeout_sec,
                )
                data = resp.json() if resp.content else {}
                if resp.ok:
                    return RecognitionServiceResponse(
                        event_id=str(data.get("event_id", event_id)),
                        status=str(data.get("status", "success")),
                        card=data.get("card"),
                        cards=list(data.get("cards") or []),
                        confidence=float(data.get("confidence", 0.0)),
                    )
                last_err = str(data.get("error") or f"HTTP {resp.status_code}")
                if 400 <= resp.status_code < 500:
                    break
            except requests.Timeout:
                last_err = f"timeout after {self.timeout_sec:.0f}s"
            except requests.RequestException as exc:
                last_err = str(exc)

        return RecognitionServiceResponse(
            event_id=event_id,
            status="error",
            card=None,
            cards=[],
            confidence=0.0,
            error=last_err,
        )

    def sync_overlay_seats(self, seats: list[dict[str, Any]]) -> bool:
        """Register connected camera seats with the Express OBS overlay hub."""
        if not self.publish_to_overlay:
            return False
        url = urljoin(self.endpoint_url, "/api/overlay/seats")
        try:
            resp = requests.post(url, json={"seats": seats}, timeout=3.0)
            return resp.ok
        except requests.RequestException:
            return False
