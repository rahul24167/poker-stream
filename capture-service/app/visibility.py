from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from .models import BoundingBox, VisibilityResult


class VisibilityDetector(ABC):
    """Stage 3 abstraction: determines ONLY whether a card face is visible and where."""

    @abstractmethod
    def detect(self, roi_bgr: np.ndarray) -> VisibilityResult:
        raise NotImplementedError


def _paper_redness(bgr: np.ndarray, ink_mask: np.ndarray, paper_mask: np.ndarray) -> float:
    """Paper-normalized R-G redness index in [-1, 1] for red vs black ink check."""
    if not np.any(ink_mask):
        return 0.0
    ink_g = float(np.mean(bgr[:, :, 1][ink_mask]))
    ink_r = float(np.mean(bgr[:, :, 2][ink_mask]))
    if np.any(paper_mask):
        pap_g = float(np.mean(bgr[:, :, 1][paper_mask]))
        pap_r = float(np.mean(bgr[:, :, 2][paper_mask]))
    else:
        pap_g, pap_r = 200.0, 200.0
    rg_diff = (ink_r - ink_g) - 0.55 * (pap_r - pap_g)
    return rg_diff / max(pap_r, pap_g, 80.0)


def _normalize_glyph(mask: np.ndarray, target_wh: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Tight-crop binary glyph mask, pad inside target box, and soft-blur for NCC matching."""
    ys, xs = np.where(mask > 127)
    if len(xs) == 0 or len(ys) == 0:
        tw, th = target_wh
        return np.zeros((th, tw), dtype=np.float32), 1.0
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cropped = (mask[y0:y1, x0:x1] > 127).astype(np.float32)
    aspect = cropped.shape[1] / float(max(cropped.shape[0], 1))

    tw, th = target_wh
    pad = 3
    iw = max(8, tw - 2 * pad)
    ih = max(8, th - 2 * pad)
    resized = cv2.resize(cropped, (iw, ih), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw), dtype=np.float32)
    canvas[pad : pad + ih, pad : pad + iw] = resized
    blurred = cv2.GaussianBlur(canvas, (3, 3), 0.8)
    return blurred, aspect


def _ncc_score(obs: np.ndarray, tpl: np.ndarray, obs_aspect: float, tpl_aspect: float) -> float:
    res = cv2.matchTemplate(obs, tpl, cv2.TM_CCOEFF_NORMED)
    corr = max(0.0, float(res[0, 0]))
    ratio_diff = abs(np.log(max(obs_aspect, 0.05) / max(tpl_aspect, 0.05)))
    return float(corr * np.exp(-0.20 * ratio_diff))


def _default_templates_root() -> Path | None:
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd(), Path.cwd().parent]:
        cand = parent / "templates"
        if (cand / "default" / "ranks").is_dir():
            return cand
    return None


class OpenCvCardVisibilityDetector(VisibilityDetector):
    """
    Fast OpenCV card-face visibility detector built around corner-index geometry
    and optional glyph NCC verification against rank/suit templates.
    Distinguishes lifted face-up cards from face-down card backs, hovering hands,
    and background clutter without running full card-identification VLM calls.
    """

    def __init__(
        self,
        max_proc_dim: int = 560,
        min_confidence: float = 0.72,
        templates_root: str | Path | None = None,
    ) -> None:
        self.max_proc_dim = max_proc_dim
        self.min_confidence = min_confidence
        self._rank_tpls: list[tuple[str, np.ndarray, float]] = []
        self._suit_tpls: list[tuple[str, np.ndarray, float]] = []

        root = Path(templates_root) if templates_root else _default_templates_root()
        if root is not None:
            self._load_templates(root)

    def _load_templates(self, root: Path) -> None:
        for sub_dir, target_list, size in [
            ("ranks", self._rank_tpls, (48, 64)),
            ("suits", self._suit_tpls, (48, 48)),
        ]:
            # Prefer deck-calibrated templates if present, else default
            for tier in ("deck", "default"):
                d = root / tier / sub_dir
                if not d.is_dir():
                    continue
                for p in sorted(d.glob("*.png")):
                    label = p.stem.split("_")[0]
                    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    norm, asp = _normalize_glyph(img, size)
                    target_list.append((label, norm, asp))

    def _match_rank(self, rank_mask: np.ndarray) -> float:
        if not self._rank_tpls:
            return 0.70
        obs, asp = _normalize_glyph(rank_mask, (48, 64))
        return max((_ncc_score(obs, t, asp, ta) for _, t, ta in self._rank_tpls), default=0.0)

    def _match_suit(self, suit_mask: np.ndarray, is_red: bool | None) -> float:
        if not self._suit_tpls:
            return 0.70
        obs, asp = _normalize_glyph(suit_mask, (48, 48))
        best = 0.0
        for label, tpl, ta in self._suit_tpls:
            if is_red is True and label not in ("hearts", "diamonds"):
                continue
            if is_red is False and label not in ("spades", "clubs"):
                continue
            sc = _ncc_score(obs, tpl, asp, ta)
            if sc > best:
                best = sc
        return best

    def detect(self, roi_bgr: np.ndarray) -> VisibilityResult:
        if roi_bgr is None or roi_bgr.size == 0:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="empty_roi")

        orig_h, orig_w = roi_bgr.shape[:2]
        scale = min(1.0, float(self.max_proc_dim) / float(max(orig_w, orig_h)))
        if scale < 1.0:
            proc_w = max(64, int(round(orig_w * scale)))
            proc_h = max(64, int(round(orig_h * scale)))
            bgr = cv2.resize(roi_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            proc_w, proc_h = orig_w, orig_h
            bgr = roi_bgr

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        k_env = cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27))
        paper_bg = cv2.dilate(gray, k_env)
        stroke_mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 11
        )
        dark_ratio = 1.0 - (gray.astype(np.float32) / np.maximum(paper_bg.astype(np.float32), 1.0))
        suit_mask = ((dark_ratio >= 0.34) & (paper_bg >= 80)).astype(np.uint8) * 255

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(stroke_mask, connectivity=8)

        min_rh = max(14, int(round(proc_h * 0.04)))
        max_rh = max(min_rh + 6, int(round(proc_h * 0.36)))
        max_rw = max(14, int(round(proc_w * 0.25)))

        raw_boxes: list[tuple[int, int, int, int, int]] = []
        for idx in range(1, num_labels):
            x = int(stats[idx, cv2.CC_STAT_LEFT])
            y = int(stats[idx, cv2.CC_STAT_TOP])
            w = int(stats[idx, cv2.CC_STAT_WIDTH])
            h = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])

            if x < 4 or y < 4 or x + w > proc_w - 4 or y + h > proc_h - 4:
                continue
            if h < min_rh or h > max_rh or w < 4 or w > max_rw or area < 40:
                continue
            if w / float(max(h, 1)) > 1.35:
                continue
            raw_boxes.append((x, y, w, h, area))

        if not raw_boxes:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="no_rank_candidates")

        # Merge '1' + '0' -> '10'
        raw_boxes.sort(key=lambda b: b[0])
        used = [False] * len(raw_boxes)
        rank_boxes: list[tuple[int, int, int, int]] = []
        for i, (x1, y1, w1, h1, _) in enumerate(raw_boxes):
            if used[i]:
                continue
            used[i] = True
            if w1 / float(h1) <= 0.48:
                best_j = -1
                best_gap = 1e9
                for j, (x2, y2, w2, h2, _) in enumerate(raw_boxes):
                    if used[j] or x2 < x1:
                        continue
                    gap = x2 - (x1 + w1)
                    if -2 <= gap <= h1 * 0.48 and abs(y1 - y2) <= h1 * 0.25 and abs(h1 - h2) <= h1 * 0.3:
                        if gap < best_gap:
                            best_gap = gap
                            best_j = j
                if best_j >= 0:
                    used[best_j] = True
                    x2, y2, w2, h2, _ = raw_boxes[best_j]
                    nx0, ny0 = min(x1, x2), min(y1, y2)
                    nx1, ny1 = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
                    rank_boxes.append((nx0, ny0, nx1 - nx0, ny1 - ny0))
                    continue
            rank_boxes.append((x1, y1, w1, h1))

        matched_corners: list[tuple[int, int, int, int, float]] = []
        for rx, ry, rw, rh in rank_boxes:
            pad = max(6, int(round(rh * 0.22)))
            px0, py0 = max(0, rx - pad), max(0, ry - pad)
            px1, py1 = min(proc_w, rx + rw + pad), min(proc_h, ry + rh + pad)

            patch_gray = gray[py0:py1, px0:px1]
            patch_sat = sat[py0:py1, px0:px1]
            patch_stroke = stroke_mask[py0:py1, px0:px1] > 0
            paper_px = ~patch_stroke

            if np.count_nonzero(paper_px) < 16 or np.count_nonzero(patch_stroke) < 12:
                continue

            paper_p85 = float(np.percentile(patch_gray[paper_px], 85))
            paper_sat_med = float(np.median(patch_sat[paper_px]))
            ink_p25 = float(np.percentile(patch_gray[patch_stroke], 25))
            ink_contrast = paper_p85 - ink_p25
            white_frac = float(
                np.count_nonzero((patch_gray[paper_px] >= 115) & (patch_sat[paper_px] <= 80))
            ) / float(np.count_nonzero(paper_px))

            if paper_p85 < 115.0 or paper_sat_med > 78.0 or ink_contrast < 24.0 or white_frac < 0.45:
                continue

            rank_glyph = stroke_mask[ry : ry + rh, rx : rx + rw]
            rank_score = self._match_rank(rank_glyph)
            if rank_score < 0.54:
                continue

            rank_bgr = bgr[ry : ry + rh, rx : rx + rw]
            rank_ink = rank_glyph > 0
            rank_red = _paper_redness(rank_bgr, rank_ink, ~rank_ink)

            sy0 = min(proc_h - 1, ry + int(round(rh * 0.85)))
            sy1 = min(proc_h, ry + int(round(rh * 2.35)))
            sx0 = max(0, rx - max(4, int(round(rw * 0.35))))
            sx1 = min(proc_w, rx + rw + max(4, int(round(rw * 0.35))))
            if sy1 - sy0 < 8 or sx1 - sx0 < 8:
                continue

            sub_suit = suit_mask[sy0:sy1, sx0:sx1]
            s_num, _, s_stats, _ = cv2.connectedComponentsWithStats(sub_suit, connectivity=8)

            best_pair_score = 0.0
            best_suit_box: tuple[int, int, int, int] | None = None
            rcx = rx + rw * 0.5
            for si in range(1, s_num):
                lx = int(s_stats[si, cv2.CC_STAT_LEFT])
                ly = int(s_stats[si, cv2.CC_STAT_TOP])
                sw = int(s_stats[si, cv2.CC_STAT_WIDTH])
                sh = int(s_stats[si, cv2.CC_STAT_HEIGHT])
                sarea = int(s_stats[si, cv2.CC_STAT_AREA])
                ax, ay = sx0 + lx, sy0 + ly

                if sh < max(7, rh * 0.32) or sh > rh * 1.15 or sw < max(6, rh * 0.25):
                    continue
                fill = sarea / float(max(sw * sh, 1))
                if fill < 0.30 or fill > 0.92 or sarea < 30:
                    continue
                scx = ax + sw * 0.5
                if abs(scx - rcx) > max(rw, rh) * 0.65:
                    continue

                suit_glyph = suit_mask[ay : ay + sh, ax : ax + sw]
                suit_bgr = bgr[ay : ay + sh, ax : ax + sw]
                suit_ink = suit_glyph > 0
                suit_red = _paper_redness(suit_bgr, suit_ink, ~suit_ink)

                if (rank_red >= 0.08 and suit_red <= 0.01) or (rank_red <= 0.01 and suit_red >= 0.08):
                    continue

                combined_red = 0.5 * (rank_red + suit_red)
                is_red: bool | None = True if combined_red >= 0.10 else False if combined_red <= 0.04 else None
                suit_score = self._match_suit(suit_glyph, is_red)
                if suit_score < 0.58:
                    continue

                pair_score = 0.5 * (rank_score + suit_score)
                if pair_score > best_pair_score:
                    best_pair_score = pair_score
                    best_suit_box = (ax, ay, sw, sh)

            if best_suit_box is not None:
                ax, ay, sw, sh = best_suit_box
                cx0, cy0 = min(rx, ax), min(ry, ay)
                cx1, cy1 = max(rx + rw, ax + sw), max(ry + rh, ay + sh)
                cw, ch = cx1 - cx0, cy1 - cy0
                if cw >= 16 and ch >= 24:
                    matched_corners.append((cx0, cy0, cw, ch, best_pair_score))

        if not matched_corners:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="no_rank_suit_pair")

        ux0 = min(c[0] for c in matched_corners)
        uy0 = min(c[1] for c in matched_corners)
        ux1 = max(c[0] + c[2] for c in matched_corners)
        uy1 = max(c[1] + c[3] for c in matched_corners)

        inv = 1.0 / scale
        bx = max(0, int(round((ux0 - 14) * inv)))
        by = max(0, int(round((uy0 - 12) * inv)))
        bx1 = min(orig_w, int(round((ux1 + 20) * inv)))
        by1 = min(orig_h, int(round((uy1 + 16) * inv)))

        crop_lab = cv2.cvtColor(roi_bgr[by:by1, bx:bx1], cv2.COLOR_BGR2Lab)
        crop_hsv = cv2.cvtColor(roi_bgr[by:by1, bx:bx1], cv2.COLOR_BGR2HSV)
        skin_or_dark = (crop_lab[:, :, 0] < 85) | (
            (crop_hsv[:, :, 1] > 70) & (crop_hsv[:, :, 0] <= 25)
        )
        obs_ratio = float(np.count_nonzero(skin_or_dark)) / float(max(crop_lab.shape[0] * crop_lab.shape[1], 1))

        best_pair = max(c[4] for c in matched_corners)
        conf = float(max(0.0, min(1.0, best_pair)))

        if conf < self.min_confidence:
            return VisibilityResult(
                card_visible=False,
                confidence=conf,
                bounding_box=BoundingBox(x=bx, y=by, width=bx1 - bx, height=by1 - by),
                obstruction_ratio=obs_ratio,
                reason="low_pair_confidence",
            )

        return VisibilityResult(
            card_visible=True,
            confidence=conf,
            bounding_box=BoundingBox(x=bx, y=by, width=bx1 - bx, height=by1 - by),
            obstruction_ratio=obs_ratio,
            reason=f"rank_suit_pairs({len(matched_corners)})",
        )


class YoloOnnxVisibilityDetector(VisibilityDetector):
    """
    Pluggable ONNX/YOLO card-visibility detector using OpenCV DNN.
    Expects a standard YOLO ONNX export predicting card_face bounding boxes.
    """

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        input_size: int = 640,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX visibility model not found: {self.model_path}")
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self._net = cv2.dnn.readNetFromONNX(str(self.model_path))

    def detect(self, roi_bgr: np.ndarray) -> VisibilityResult:
        if roi_bgr is None or roi_bgr.size == 0:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="empty_roi")

        h, w = roi_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            roi_bgr,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        out = self._net.forward()

        preds = np.squeeze(out)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
            preds = preds.T
        if preds.ndim != 2 or preds.shape[1] < 5:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="invalid_yolo_shape")

        boxes: list[list[int]] = []
        scores: list[float] = []
        sx = w / float(self.input_size)
        sy = h / float(self.input_size)

        for row in preds:
            cls_scores = row[4:]
            conf = float(np.max(cls_scores))
            if conf < self.conf_threshold:
                continue
            cx, cy, bw, bh = row[:4]
            x = max(0, int((cx - bw / 2.0) * sx))
            y = max(0, int((cy - bh / 2.0) * sy))
            bw_px = max(1, min(w - x, int(bw * sx)))
            bh_px = max(1, min(h - y, int(bh * sy)))
            boxes.append([x, y, bw_px, bh_px])
            scores.append(conf)

        if not boxes:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="yolo_no_card")

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.nms_threshold)
        if len(indices) == 0:
            return VisibilityResult(card_visible=False, confidence=0.0, reason="yolo_nms_empty")

        flat = [int(i[0]) if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in indices]
        x0 = min(boxes[i][0] for i in flat)
        y0 = min(boxes[i][1] for i in flat)
        x1 = max(boxes[i][0] + boxes[i][2] for i in flat)
        y1 = max(boxes[i][1] + boxes[i][3] for i in flat)
        best_conf = max(scores[i] for i in flat)

        return VisibilityResult(
            card_visible=True,
            confidence=best_conf,
            bounding_box=BoundingBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0),
            obstruction_ratio=0.0,
            reason="yolo_card_visible",
        )
