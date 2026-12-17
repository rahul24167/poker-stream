import type { CardPrediction, PreprocessedFrame } from "../cv/types.js";
import type { BrowserQualityMetrics } from "./frameQuality.js";

export type CardGateState = "watching" | "bursting" | "cooldown";

export interface CardGateConfig {
  /** Fallback max window (ms) when waiting for a 2nd card corner before submitting a 1-corner crop. */
  burstWindowMs: number;
  /** Shorter settle window (ms) once 2+ confident card corners appear during a burst. */
  twoCornerSettleMs?: number;
  /** Minimum confident corners treated as a complete multi-card peel (default 2). */
  targetCornerCount?: number;
  /** Minimum delay (ms) between automatic triggers. */
  cooldownMs: number;
  /** Consecutive CV checks with corner candidates required to start burst (bypassed by strong accepted hits). */
  minHitsToStart: number;
  /** Consecutive CV checks without corners required to re-arm after cooldown. */
  clearFramesToRearm: number;
}

export interface CardGateFrameSignal {
  hasCorner: boolean;
  acceptedCount: number;
  shapeCount: number;
  maxConfidence: number;
  score: number;
  mad: number;
}

export interface CardGateStepResult {
  state: CardGateState;
  shouldTrigger: boolean;
  captureBest: boolean;
  resetBest: boolean;
  signal: CardGateFrameSignal;
}

export function createDefaultCardGateConfig(): CardGateConfig {
  return {
    burstWindowMs: 600,
    twoCornerSettleMs: 150,
    targetCornerCount: 2,
    cooldownMs: 1250,
    minHitsToStart: 2,
    clearFramesToRearm: 1,
  };
}

/**
 * Score a burst candidate frame so passing quality frames always outrank failing ones,
 * 2-corner frames always outrank 1-corner frames, and sharpness/quality breaks ties.
 */
export function computeBurstCandidateScore(
  quality: Pick<BrowserQualityMetrics, "passed" | "overallScore">,
  signal: Pick<CardGateFrameSignal, "acceptedCount" | "shapeCount">
): number {
  return (
    (quality.passed ? 100 : 0) +
    signal.acceptedCount * 10 +
    signal.shapeCount * 2 +
    quality.overallScore
  );
}

function isPlausibleCorner(
  pred: CardPrediction,
  frameW?: number,
  frameH?: number
): boolean {
  const { x, y, w, h } = pred.candidate.cornerBox;
  if (w < 16 || h < 24) return false;
  if (h < w * 0.85 || h > w * 4.8) return false;
  if (frameW !== undefined && (x < 4 || x + w > frameW - 4 || w > frameW * 0.55)) return false;
  if (frameH !== undefined && (y < 4 || y + h > frameH - 4 || h > frameH * 0.72)) return false;
  return true;
}

function percentileSorted(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.floor((q / 100) * (sorted.length - 1)))
  );
  return sorted[idx];
}

/**
 * Verify that a detected corner actually sits on clean, bright, low-saturation cardstock
 * (rejects moving hands/skin, dark table wood, and dense patterned card backs).
 */
export function hasCleanCardstockAroundCorner(
  prep: PreprocessedFrame,
  pred: CardPrediction
): boolean {
  const box = pred.candidate.cornerBox;
  const pad = Math.max(6, Math.round(pred.candidate.rankBox.h * 0.22));
  const px0 = Math.max(0, box.x - pad);
  const py0 = Math.max(0, box.y - pad);
  const px1 = Math.min(prep.width, box.x + box.w + pad);
  const py1 = Math.min(prep.height, box.y + box.h + pad);
  if (px1 - px0 < 12 || py1 - py0 < 12) return false;

  const paperGrays: number[] = [];
  const paperSats: number[] = [];
  const inkGrays: number[] = [];
  let totalPx = 0;

  for (let y = py0; y < py1; y++) {
    const rowOff = y * prep.width;
    for (let x = px0; x < px1; x++) {
      const idx = rowOff + x;
      totalPx++;
      if (prep.strokeMask[idx] > 0) {
        inkGrays.push(prep.gray[idx]);
      } else {
        paperGrays.push(prep.gray[idx]);
        paperSats.push(prep.sat[idx]);
      }
    }
  }

  if (paperGrays.length < 16 || inkGrays.length < 12 || totalPx === 0) {
    return false;
  }

  paperGrays.sort((a, b) => a - b);
  paperSats.sort((a, b) => a - b);
  inkGrays.sort((a, b) => a - b);

  const paperP85 = percentileSorted(paperGrays, 85);
  const paperSatMed = percentileSorted(paperSats, 50);
  const inkP25 = percentileSorted(inkGrays, 25);
  const inkContrast = paperP85 - inkP25;

  if (paperP85 < 82 || paperSatMed > 68 || inkContrast < 22) {
    return false;
  }

  const minCleanLuma = Math.max(70, paperP85 * 0.72);
  let cleanPaperCount = 0;
  for (let i = 0; i < paperGrays.length; i++) {
    if (paperGrays[i] >= minCleanLuma && paperSats[i] <= 72) {
      cleanPaperCount++;
    }
  }

  return cleanPaperCount / totalPx >= 0.42;
}

/**
 * Evaluate pure-TS CV predictions to distinguish real lifted card corners from
 * face-down patterned card backs, gripping hands, or frame-border background edges.
 */
export function evaluateCvPredictions(
  predictions: readonly CardPrediction[],
  mad: number,
  frameWidth?: number,
  frameHeight?: number,
  preprocessed?: PreprocessedFrame
): CardGateFrameSignal {
  const plausible = predictions.filter(
    (p) =>
      isPlausibleCorner(p, frameWidth, frameHeight) &&
      (!preprocessed || hasCleanCardstockAroundCorner(preprocessed, p))
  );
  const accepted = plausible.filter((p) => p.accepted && p.confidence >= 0.66);
  const shapeMatched = plausible.filter(
    (p) => !p.accepted && p.rankScore >= 0.54 && p.suitScore >= 0.58 && p.confidence >= 0.58
  );

  let maxConfidence = 0;
  for (const p of accepted) {
    if (p.confidence > maxConfidence) maxConfidence = p.confidence;
  }

  // Require at least one confident accepted card corner (never trigger on rejected ambiguous blobs alone)
  const hasCorner = accepted.length >= 1;
  const score = hasCorner
    ? accepted.length * 2.5 +
      shapeMatched.length * 1.2 +
      maxConfidence * 1.5 -
      Math.min(Math.max(mad, 0), 15) * 0.04
    : 0;

  return {
    hasCorner,
    acceptedCount: accepted.length,
    shapeCount: shapeMatched.length,
    maxConfidence,
    score,
    mad,
  };
}

/**
 * Pure TypeScript peel-corner gate + short peak-burst selector.
 * Ignores static background edges and face-down hands, requires recent peel motion,
 * starts a short burst when a lifted card corner appears, and emits `shouldTrigger: true`
 * for the highest-scoring peak frame.
 */
export class CardCornerGate {
  private state: CardGateState = "watching";
  private hitStreak = 0;
  private clearStreak = 0;
  private dropFrames = 0;
  private burstStartMs = 0;
  private twoCornerSeenAtMs: number | null = null;
  private bestScore = -Infinity;
  private lastTriggerMs = -Infinity;
  private lastMotionMs = -Infinity;

  constructor(public readonly cfg: CardGateConfig = createDefaultCardGateConfig()) {}

  public reset(): void {
    this.state = "watching";
    this.hitStreak = 0;
    this.clearStreak = 0;
    this.dropFrames = 0;
    this.burstStartMs = 0;
    this.twoCornerSeenAtMs = null;
    this.bestScore = -Infinity;
    this.lastTriggerMs = -Infinity;
    this.lastMotionMs = -Infinity;
  }

  public getState(): CardGateState {
    return this.state;
  }

  public update(
    signal: CardGateFrameSignal,
    nowMs: number,
    canTrigger = true
  ): CardGateStepResult {
    const targetCornerCount = Math.max(1, this.cfg.targetCornerCount ?? 2);
    const twoCornerSettleMs = Math.max(0, this.cfg.twoCornerSettleMs ?? 150);

    if (signal.mad >= 2.6) {
      this.lastMotionMs = nowMs;
    }

    if (this.state === "watching") {
      const hadRecentMotion = nowMs - this.lastMotionMs <= 1500;
      if (signal.hasCorner && hadRecentMotion) {
        this.hitStreak++;
        const strongImmediate = signal.acceptedCount >= 1 && signal.maxConfidence >= 0.8;
        if (strongImmediate || this.hitStreak >= this.cfg.minHitsToStart) {
          this.state = "bursting";
          this.burstStartMs = nowMs;
          this.twoCornerSeenAtMs = signal.acceptedCount >= targetCornerCount ? nowMs : null;
          this.bestScore = signal.score;
          this.dropFrames = 0;
          return {
            state: this.state,
            shouldTrigger: false,
            captureBest: true,
            resetBest: false,
            signal,
          };
        }
        return {
          state: this.state,
          shouldTrigger: false,
          captureBest: false,
          resetBest: false,
          signal,
        };
      }

      this.hitStreak = 0;
      return {
        state: this.state,
        shouldTrigger: false,
        captureBest: false,
        resetBest: true,
        signal,
      };
    }

    if (this.state === "bursting") {
      let captureBest = false;
      if (signal.hasCorner) {
        this.dropFrames = 0;
        if (this.twoCornerSeenAtMs === null && signal.acceptedCount >= targetCornerCount) {
          this.twoCornerSeenAtMs = nowMs;
        }
        if (signal.score >= this.bestScore) {
          this.bestScore = signal.score;
          captureBest = true;
        }
      } else {
        this.dropFrames++;
      }

      const twoCornerSettled =
        this.twoCornerSeenAtMs !== null && nowMs - this.twoCornerSeenAtMs >= twoCornerSettleMs;
      const maxWaitMs =
        this.twoCornerSeenAtMs !== null
          ? this.cfg.burstWindowMs + twoCornerSettleMs
          : this.cfg.burstWindowMs;
      const burstExpired = nowMs - this.burstStartMs >= maxWaitMs;
      const quickDrop = !signal.hasCorner && this.dropFrames >= 1;

      if (canTrigger && (twoCornerSettled || burstExpired || quickDrop)) {
        this.state = "cooldown";
        this.lastTriggerMs = nowMs;
        this.hitStreak = 0;
        this.dropFrames = 0;
        this.twoCornerSeenAtMs = null;
        this.bestScore = -Infinity;
        this.clearStreak = signal.hasCorner ? 0 : 1;
        return {
          state: this.state,
          shouldTrigger: true,
          captureBest,
          resetBest: false,
          signal,
        };
      }

      return {
        state: this.state,
        shouldTrigger: false,
        captureBest,
        resetBest: false,
        signal,
      };
    }

    // Cooldown: wait for cooldownMs AND cards lowered (no corners) before re-arming.
    if (!signal.hasCorner) {
      this.clearStreak++;
    } else {
      this.clearStreak = 0;
    }

    if (
      nowMs - this.lastTriggerMs >= this.cfg.cooldownMs &&
      this.clearStreak >= this.cfg.clearFramesToRearm
    ) {
      this.state = "watching";
      this.hitStreak = 0;
      this.dropFrames = 0;
      this.twoCornerSeenAtMs = null;
      this.bestScore = -Infinity;
      return {
        state: this.state,
        shouldTrigger: false,
        captureBest: false,
        resetBest: true,
        signal,
      };
    }

    return {
      state: this.state,
      shouldTrigger: false,
      captureBest: false,
      resetBest: false,
      signal,
    };
  }
}
