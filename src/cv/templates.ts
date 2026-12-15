import { RANKS, SUITS, type RecognizerConfig } from "./config.js";
import { tightCropMask } from "./detector.js";
import type { BinaryMask, TemplateEntry, TemplatePayload } from "./types.js";

/**
 * Resize a binary mask using pixel-area averaging when downscaling or bilinear
 * sampling when upscaling, returning values in [0, 1].
 */
function resizeMaskToFloat(mask: BinaryMask, dstW: number, dstH: number): Float32Array {
  const out = new Float32Array(dstW * dstH);
  const scaleX = mask.width / dstW;
  const scaleY = mask.height / dstH;

  for (let dy = 0; dy < dstH; dy++) {
    const sy0 = dy * scaleY;
    const sy1 = (dy + 1) * scaleY;
    const iy0 = Math.floor(sy0);
    const iy1 = Math.min(mask.height - 1, Math.floor(sy1));

    for (let dx = 0; dx < dstW; dx++) {
      const sx0 = dx * scaleX;
      const sx1 = (dx + 1) * scaleX;
      const ix0 = Math.floor(sx0);
      const ix1 = Math.min(mask.width - 1, Math.floor(sx1));

      let sum = 0;
      let cnt = 0;
      for (let sy = iy0; sy <= iy1; sy++) {
        for (let sx = ix0; sx <= ix1; sx++) {
          sum += mask.data[sy * mask.width + sx] > 127 ? 1 : 0;
          cnt++;
        }
      }
      out[dy * dstW + dx] = cnt > 0 ? sum / cnt : 0;
    }
  }
  return out;
}

/** Separable 3-tap Gaussian blur [1, 2, 1] / 4 (keeps suit notches sharp). */
function gaussianBlur3(src: Float32Array, w: number, h: number): Float32Array {
  const k = [1, 2, 1];
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const rowOff = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -1; i <= 1; i++) {
        const sx = Math.min(w - 1, Math.max(0, x + i));
        acc += src[rowOff + sx] * k[i + 1];
      }
      tmp[rowOff + x] = acc / 4;
    }
  }

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let i = -1; i <= 1; i++) {
        const sy = Math.min(h - 1, Math.max(0, y + i));
        acc += tmp[sy * w + x] * k[i + 1];
      }
      out[y * w + x] = acc / 4;
    }
  }

  return out;
}

/**
 * Normalize a tight-cropped glyph mask into a soft-edged Float32 template
 * with a 3px zero border, preserving original aspectRatio for scoring.
 */
export function normalizeGlyph(
  mask: BinaryMask,
  targetSize: [number, number]
): { maskNorm: Float32Array; aspectRatio: number } {
  const cropped = tightCropMask(mask);
  const aspectRatio = cropped.width / Math.max(cropped.height, 1);

  const [tw, th] = targetSize;
  const pad = 3;
  const innerW = Math.max(tw - 2 * pad, 8);
  const innerH = Math.max(th - 2 * pad, 8);
  const inner = resizeMaskToFloat(cropped, innerW, innerH);

  const canvas = new Float32Array(tw * th);
  for (let y = 0; y < innerH; y++) {
    const dstOff = (y + pad) * tw + pad;
    const srcOff = y * innerW;
    for (let x = 0; x < innerW; x++) {
      canvas[dstOff + x] = inner[srcOff + x];
    }
  }

  return {
    maskNorm: gaussianBlur3(canvas, tw, th),
    aspectRatio,
  };
}

/**
 * Universal template library usable identically in Node/Express and the Browser.
 */
export class TemplateLibrary {
  public ranks = new Map<string, TemplateEntry[]>();
  public suits = new Map<string, TemplateEntry[]>();
  public calibratedRanks = 0;
  public calibratedSuits = 0;

  constructor(private readonly cfg: RecognizerConfig, payload?: TemplatePayload) {
    if (payload) {
      this.loadFromPayload(payload);
    }
  }

  public loadFromPayload(payload: TemplatePayload): void {
    this.ranks.clear();
    this.suits.clear();

    const deckRanks = new Map<string, TemplateEntry[]>();
    const defRanks = new Map<string, TemplateEntry[]>();

    for (const item of payload.ranks) {
      const mask: BinaryMask = {
        width: item.width,
        height: item.height,
        data: Uint8Array.from(item.pixels, (v) => (v > 0 ? 255 : 0)),
      };
      const { maskNorm, aspectRatio } = normalizeGlyph(mask, this.cfg.rankSize);
      const entry: TemplateEntry = {
        label: item.label,
        maskNorm,
        aspectRatio,
        source: item.source,
      };
      const targetMap = item.source === "deck" ? deckRanks : defRanks;
      const list = targetMap.get(item.label) ?? [];
      list.push(entry);
      targetMap.set(item.label, list);
    }

    for (const r of RANKS) {
      this.ranks.set(r, deckRanks.get(r) ?? defRanks.get(r) ?? []);
    }

    const deckSuits = new Map<string, TemplateEntry[]>();
    const defSuits = new Map<string, TemplateEntry[]>();

    for (const item of payload.suits) {
      const mask: BinaryMask = {
        width: item.width,
        height: item.height,
        data: Uint8Array.from(item.pixels, (v) => (v > 0 ? 255 : 0)),
      };
      const { maskNorm, aspectRatio } = normalizeGlyph(mask, this.cfg.suitSize);
      const entry: TemplateEntry = {
        label: item.label,
        maskNorm,
        aspectRatio,
        source: item.source,
      };
      const targetMap = item.source === "deck" ? deckSuits : defSuits;
      const list = targetMap.get(item.label) ?? [];
      list.push(entry);
      targetMap.set(item.label, list);
    }

    for (const s of SUITS) {
      this.suits.set(s, deckSuits.get(s) ?? defSuits.get(s) ?? []);
    }

    this.calibratedRanks = payload.calibratedSummary.ranks;
    this.calibratedSuits = payload.calibratedSummary.suits;
  }
}
