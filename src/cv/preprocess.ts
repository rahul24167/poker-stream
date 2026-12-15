import type { PreprocessConfig } from "./config.js";
import type { PreprocessedFrame, RgbaFrame } from "./types.js";

/**
 * Separable O(W*H) 2D box blur using a horizontal + vertical sliding window.
 * Running two passes closely approximates a Gaussian blur with zero allocations
 * per pixel.
 */
function boxBlur(
  src: Float32Array | Uint8Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  const horiz = new Float32Array(width * height);
  const out = new Float32Array(width * height);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    let sum = 0;
    let count = 0;
    for (let x = 0; x <= Math.min(radius, width - 1); x++) {
      sum += src[rowOff + x];
      count++;
    }
    for (let x = 0; x < width; x++) {
      horiz[rowOff + x] = sum / count;
      const removeIdx = x - radius;
      const addIdx = x + radius + 1;
      if (removeIdx >= 0) {
        sum -= src[rowOff + removeIdx];
        count--;
      }
      if (addIdx < width) {
        sum += src[rowOff + addIdx];
        count++;
      }
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let sum = 0;
    let count = 0;
    for (let y = 0; y <= Math.min(radius, height - 1); y++) {
      sum += horiz[y * width + x];
      count++;
    }
    for (let y = 0; y < height; y++) {
      out[y * width + x] = sum / count;
      const removeIdx = y - radius;
      const addIdx = y + radius + 1;
      if (removeIdx >= 0) {
        sum -= horiz[removeIdx * width + x];
        count--;
      }
      if (addIdx < height) {
        sum += horiz[addIdx * width + x];
        count++;
      }
    }
  }

  return out;
}

/**
 * Separable O(W*H) 2D morphological dilation (local maximum) using a
 * monotonic deque in 1D horizontal then vertical passes.
 */
function dilateMax(src: Uint8Array, width: number, height: number, radius: number): Float32Array {
  const horiz = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  const deque = new Int32Array(Math.max(width, height));

  // Horizontal max
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    let head = 0;
    let tail = 0;
    for (let x = 0; x < width + radius; x++) {
      if (x < width) {
        const val = src[rowOff + x];
        while (tail > head && src[rowOff + deque[tail - 1]] <= val) {
          tail--;
        }
        deque[tail++] = x;
      }
      const winOut = x - radius;
      if (winOut >= 0) {
        while (head < tail && deque[head] < winOut - radius) {
          head++;
        }
        horiz[rowOff + winOut] = src[rowOff + deque[head]];
      }
    }
  }

  // Vertical max
  for (let x = 0; x < width; x++) {
    let head = 0;
    let tail = 0;
    for (let y = 0; y < height + radius; y++) {
      if (y < height) {
        const val = horiz[y * width + x];
        while (tail > head && horiz[deque[tail - 1] * width + x] <= val) {
          tail--;
        }
        deque[tail++] = y;
      }
      const winOut = y - radius;
      if (winOut >= 0) {
        while (head < tail && deque[head] < winOut - radius) {
          head++;
        }
        out[winOut * width + x] = horiz[deque[head] * width + x];
      }
    }
  }

  return out;
}

/**
 * Stage 1: Compute illumination-invariant stroke and dark-ratio representations.
 *
 * - `strokeMask`: local adaptive threshold isolates Rank characters without
 *   merging into dark fingers touching the card top edge.
 * - `darkRatio`: 1 - gray / paperBg extracts solid Suit pips even when the lower
 *   part of a bent card curves into shadow.
 */
export function preprocessFrame(frame: RgbaFrame, cfg: PreprocessConfig): PreprocessedFrame {
  const { width, height, data: rgba } = frame;
  const total = width * height;
  const gray = new Uint8Array(total);
  const sat = new Uint8Array(total);

  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];

    gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
    const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
    sat[i] = maxC === 0 ? 0 : Math.round(((maxC - minC) * 255) / maxC);
  }

  // Two-pass box blur approximates a Gaussian local neighborhood for adaptive threshold.
  const adaptRadius = Math.max(3, Math.floor(cfg.adaptiveBlockSize / 3));
  const localMean = boxBlur(boxBlur(gray, width, height, adaptRadius), width, height, adaptRadius);

  const strokeMask = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    // Scale threshold slightly with local brightness so dim cards don't lose thin strokes.
    const cDyn = Math.max(5, Math.min(cfg.adaptiveC, localMean[i] * 0.1));
    if (gray[i] < localMean[i] - cDyn) {
      strokeMask[i] = 255;
    }
  }

  // Local paper brightness envelope via morphological dilation + smoothing.
  const bgRadius = Math.max(5, Math.floor(cfg.bgKernelSize / 2));
  const dilated = dilateMax(gray, width, height, bgRadius);
  const blurRadius = Math.max(3, Math.floor(bgRadius * 0.65));
  const paperBg = boxBlur(boxBlur(dilated, width, height, blurRadius), width, height, blurRadius);

  const darkRatio = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    darkRatio[i] = 1.0 - (gray[i] + 5.0) / Math.max(paperBg[i] + 5.0, 1.0);
  }

  return {
    width,
    height,
    rgba,
    gray,
    sat,
    strokeMask,
    paperBg,
    darkRatio,
  };
}
