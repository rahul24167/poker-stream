from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import BoundingBox


class CardCropper:
    """
    Stage 5: Extracts the visible card region with generous padding so rank & suit
    are never cut off, preserving original pixel resolution and archiving both
    full and cropped images for troubleshooting.
    """

    def __init__(
        self,
        padding_x_ratio: float = 0.90,
        padding_y_ratio: float = 0.38,
        min_pad_px: int = 28,
        encode_ext: str = ".jpg",
        jpeg_quality: int = 94,
        archive_dir: str | Path | None = "captures",
    ) -> None:
        self.padding_x_ratio = padding_x_ratio
        self.padding_y_ratio = padding_y_ratio
        self.min_pad_px = min_pad_px
        self.encode_ext = encode_ext if encode_ext.startswith(".") else f".{encode_ext}"
        self.jpeg_quality = jpeg_quality
        self.archive_dir = Path(archive_dir) if archive_dir else None

    def crop_card_region(
        self,
        full_bgr: np.ndarray,
        roi_offset: tuple[int, int],
        card_box_in_roi: BoundingBox,
    ) -> tuple[np.ndarray, BoundingBox]:
        fh, fw = full_bgr.shape[:2]
        rx, ry = roi_offset
        abs_x = rx + card_box_in_roi.x
        abs_y = ry + card_box_in_roi.y
        bw = card_box_in_roi.width
        bh = card_box_in_roi.height

        pad_x = max(self.min_pad_px, int(round(bw * self.padding_x_ratio)))
        pad_y = max(self.min_pad_px, int(round(bh * self.padding_y_ratio)))

        x0 = max(0, abs_x - pad_x)
        y0 = max(0, abs_y - pad_y)
        x1 = min(fw, abs_x + bw + pad_x)
        y1 = min(fh, abs_y + bh + pad_y)

        crop = full_bgr[y0:y1, x0:x1].copy()
        padded_box = BoundingBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0)
        return crop, padded_box

    def encode_image_data_url(self, bgr: np.ndarray) -> tuple[str, bytes]:
        if self.encode_ext.lower() == ".png":
            ok, buf = cv2.imencode(".png", bgr)
            mime = "image/png"
        else:
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            mime = "image/jpeg"
        if not ok:
            raise RuntimeError("Failed to encode card image")
        raw = buf.tobytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}", raw

    def save_debug_pair(
        self,
        event_id: str,
        full_bgr: np.ndarray,
        crop_bytes: bytes,
        metadata: dict[str, Any],
    ) -> tuple[str | None, str | None]:
        if self.archive_dir is None:
            return None, None
        ev_dir = self.archive_dir / event_id
        ev_dir.mkdir(parents=True, exist_ok=True)

        full_path = ev_dir / "full.jpg"
        crop_path = ev_dir / f"crop{self.encode_ext}"
        meta_path = ev_dir / "meta.json"

        cv2.imwrite(str(full_path), full_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        crop_path.write_bytes(crop_bytes)
        meta_path.write_text(json.dumps(metadata, indent=2))
        return str(full_path), str(crop_path)
