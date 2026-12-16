import type { RgbaFrame } from "../cv/types.js";
import type { BrowserQualityMetrics } from "./frameQuality.js";

export interface BufferedFrameEntry {
  frame: RgbaFrame;
  timestampMs: number;
  mad: number;
  bgDiffMad?: number;
  changedFraction?: number;
  quality: BrowserQualityMetrics;
  candidateCount: number;
  acceptedCount: number;
  shapeCount: number;
  cvScore: number;
}

export interface WindowSelectionResult {
  entry: BufferedFrameEntry;
  hasCardEvidence: boolean;
  baselineWhite: number;
}

/**
 * Fixed-capacity time-bounded ring buffer of recent camera frames so rapid
 * card peels (<200 ms) never lose their clearest exposed apex frame even
 * if AI triggering settles after the cards are already laid back down.
 */
export class RollingFrameBuffer {
  private readonly entries: BufferedFrameEntry[] = [];

  constructor(
    private readonly maxFrames = 18,
    private readonly maxAgeMs = 1800
  ) {}

  public clear(): void {
    this.entries.length = 0;
  }

  public size(): number {
    return this.entries.length;
  }

  public push(entry: BufferedFrameEntry): void {
    this.entries.push(entry);
    const cutoff = entry.timestampMs - this.maxAgeMs;
    while (
      this.entries.length > this.maxFrames ||
      (this.entries.length > 1 && this.entries[0].timestampMs < cutoff)
    ) {
      this.entries.shift();
    }
  }

  /**
   * Estimate calm pre-peel cardstock whiteFraction baseline (from stationary
   * frames before `beforeMs`) so we can distinguish newly exposed white card faces
   * from static patterned card backs already resting on the table.
   */
  public getBaselineWhiteFraction(beforeMs: number): number {
    const calmWhites: number[] = [];
    for (const e of this.entries) {
      if (e.timestampMs >= beforeMs) break;
      if (e.mad < 2.2) {
        calmWhites.push(e.quality.whiteFraction);
      }
    }
    if (calmWhites.length === 0) {
      // Fallback: lowest whiteFraction seen prior to beforeMs
      let minW = Infinity;
      for (const e of this.entries) {
        if (e.timestampMs < beforeMs && e.quality.whiteFraction < minW) {
          minW = e.quality.whiteFraction;
        }
      }
      return Number.isFinite(minW) ? minW : 0;
    }
    calmWhites.sort((a, b) => a - b);
    return calmWhites[Math.floor(calmWhites.length / 2)];
  }

  /**
   * Select the sharpest frame with strongest visible card evidence inside `[fromMs, toMs]`.
   */
  public selectBestInWindow(fromMs: number, toMs: number): WindowSelectionResult | null {
    const windowEntries = this.entries.filter(
      (e) => e.timestampMs >= fromMs && e.timestampMs <= toMs
    );
    const pool = windowEntries.length > 0 ? windowEntries : this.entries;
    if (pool.length === 0) return null;

    const baselineWhite = this.getBaselineWhiteFraction(fromMs);
    const passing = pool.filter((e) => e.quality.passed);
    const candidates = passing.length > 0 ? passing : pool;

    let best = candidates[0];
    let bestScore = -Infinity;
    let hasCardEvidence = false;

    for (const e of candidates) {
      const whiteDelta = Math.max(0, e.quality.whiteFraction - baselineWhite);
      const changed = e.changedFraction ?? 0;
      const cardSighting =
        e.acceptedCount > 0 ||
        e.shapeCount > 0 ||
        (e.candidateCount > 0 && changed >= 0.045) ||
        (changed >= 0.075 && whiteDelta >= 0.03) ||
        (e.changedFraction === undefined && (e.candidateCount > 0 || whiteDelta >= 0.045));
      if (cardSighting) {
        hasCardEvidence = true;
      }

      const blurPenalty = e.mad > 14 ? Math.min(0.8, (e.mad - 14) * 0.05) : 0;
      const score =
        e.acceptedCount * 4.0 +
        e.shapeCount * 1.8 +
        Math.min(e.candidateCount, 3) * 0.7 +
        e.cvScore * 0.6 +
        Math.min(changed, 0.5) * 3.5 +
        whiteDelta * 2.5 +
        e.quality.overallScore * 1.6 -
        blurPenalty;

      if (score > bestScore) {
        bestScore = score;
        best = e;
      }
    }

    return {
      entry: best,
      hasCardEvidence,
      baselineWhite,
    };
  }
}
