import type { RgbaFrame } from "../cv/types.js";

export interface BrowserQualityMetrics {
  sharpness: number;
  brightness: number;
  whiteFraction: number;
  overallScore: number;
  passed: boolean;
  rejectReason: string | null;
}

export interface BrowserQualityConfig {
  minSharpness: number;
  idealSharpness: number;
  minBrightness: number;
  maxBrightness: number;
}

export const DEFAULT_BROWSER_QUALITY_CONFIG: BrowserQualityConfig = {
  minSharpness: 18,
  idealSharpness: 140,
  minBrightness: 42,
  maxBrightness: 245,
};

let cachedShadowBoost = -1;
let cachedRatioLut: Float32Array | null = null;

/**
 * Build a 256-entry luminance scaling LUT that lifts shadowed card areas
 * while anchoring dark black ink strokes (< 28 luma) so rank text stays crisp.
 */
export function buildShadowLiftRatioLut(boostPercent: number): Float32Array | null {
  const boost = Math.max(0, Math.min(100, Math.round(boostPercent)));
  if (boost <= 0) return null;
  if (cachedShadowBoost === boost && cachedRatioLut) {
    return cachedRatioLut;
  }

  const t = boost / 100;
  const gamma = 1 / (1 + 1.5 * t);
  const lut = new Float32Array(256);
  lut[0] = 1;
  for (let y = 1; y < 256; y++) {
    const tInk = Math.min(1, y / 34);
    const toe = tInk * tInk;
    const lifted = Math.pow(y / 255, gamma) * 255;
    const targetY = y + (lifted - y) * toe;
    lut[y] = targetY / y;
  }

  cachedShadowBoost = boost;
  cachedRatioLut = lut;
  return lut;
}

/**
 * Brighten shadowed regions of an RGBA buffer in-place while preserving color
 * ratios (red vs black suits) and crisp dark rank strokes.
 */
export function enhanceLowLightRgbaInPlace(
  data: Uint8ClampedArray,
  boostPercent: number
): void {
  const lut = buildShadowLiftRatioLut(boostPercent);
  if (!lut) return;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    const y = Math.min(255, Math.round(0.299 * r + 0.587 * g + 0.114 * b));
    const ratio = lut[y];
    if (ratio === 1) continue;
    data[i] = Math.min(255, Math.round(r * ratio));
    data[i + 1] = Math.min(255, Math.round(g * ratio));
    data[i + 2] = Math.min(255, Math.round(b * ratio));
  }
}

/**
 * Evaluate sharpness (discrete Laplacian variance), mean brightness, and bright
 * cardstock proportion inside an RGBA crop before submitting to VLM recognition.
 */
export function assessBrowserCropQuality(
  frame: RgbaFrame,
  rect?: { x: number; y: number; w: number; h: number },
  cfg: BrowserQualityConfig = DEFAULT_BROWSER_QUALITY_CONFIG
): BrowserQualityMetrics {
  const x0 = Math.max(0, Math.min(frame.width - 1, Math.round(rect?.x ?? 0)));
  const y0 = Math.max(0, Math.min(frame.height - 1, Math.round(rect?.y ?? 0)));
  const x1 = Math.max(x0 + 1, Math.min(frame.width, Math.round((rect?.x ?? 0) + (rect?.w ?? frame.width))));
  const y1 = Math.max(y0 + 1, Math.min(frame.height, Math.round((rect?.y ?? 0) + (rect?.h ?? frame.height))));

  const rw = x1 - x0;
  const rh = y1 - y0;
  const step = Math.max(1, Math.floor(Math.max(rw, rh) / 180));
  const sw = Math.max(3, Math.floor(rw / step));
  const sh = Math.max(3, Math.floor(rh / step));

  const luma = new Float32Array(sw * sh);
  let sumLuma = 0;
  let whiteCount = 0;

  for (let sy = 0; sy < sh; sy++) {
    const py = y0 + sy * step;
    for (let sx = 0; sx < sw; sx++) {
      const px = x0 + sx * step;
      const off = (py * frame.width + px) * 4;
      const r = frame.data[off];
      const g = frame.data[off + 1];
      const b = frame.data[off + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      luma[sy * sw + sx] = y;
      sumLuma += y;

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const satRatio = maxC > 0 ? (maxC - minC) / maxC : 0;
      if (y >= 115 && satRatio <= 0.35) {
        whiteCount++;
      }
    }
  }

  const totalPx = sw * sh;
  const brightness = sumLuma / Math.max(1, totalPx);
  const whiteFraction = whiteCount / Math.max(1, totalPx);

  // Discrete 4-neighbor Laplacian variance (measures focus / motion blur)
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let sy = 1; sy < sh - 1; sy++) {
    for (let sx = 1; sx < sw - 1; sx++) {
      const idx = sy * sw + sx;
      const lap =
        luma[idx - sw] + luma[idx - 1] + luma[idx + 1] + luma[idx + sw] - 4 * luma[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }

  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const sharpness = lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  let rejectReason: string | null = null;
  if (sharpness < cfg.minSharpness) {
    rejectReason = `blurred (${sharpness.toFixed(1)})`;
  } else if (brightness < cfg.minBrightness || brightness > cfg.maxBrightness) {
    rejectReason = `poor lighting (${brightness.toFixed(0)})`;
  }

  const sharpNorm = Math.min(1, sharpness / cfg.idealSharpness);
  const brightNorm =
    brightness >= 95 && brightness <= 210
      ? 1
      : brightness < 95
        ? Math.max(0, (brightness - cfg.minBrightness) / (95 - cfg.minBrightness))
        : Math.max(0, (cfg.maxBrightness - brightness) / (cfg.maxBrightness - 210));
  const visNorm = Math.min(1, whiteFraction / 0.45);
  const overallScore = 0.52 * sharpNorm + 0.24 * brightNorm + 0.24 * visNorm;

  return {
    sharpness,
    brightness,
    whiteFraction,
    overallScore,
    passed: rejectReason === null,
    rejectReason,
  };
}
