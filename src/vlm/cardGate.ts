import type { CardPrediction } from "../cv/types.js";

export type CardGateState = "watching" | "bursting" | "cooldown";

export interface CardGateConfig {
  /** Window (ms) after first corner sighting to collect frames and pick the sharpest/highest-score peak. */
  burstWindowMs: number;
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
    burstWindowMs: 220,
    cooldownMs: 1250,
    minHitsToStart: 2,
    clearFramesToRearm: 1,
  };
}

function isPlausibleCorner(
  pred: CardPrediction,
  frameW?: number,
  frameH?: number
): boolean {
  const { x, y, w, h } = pred.candidate.cornerBox;
  if (w < 16 || h < 24) return false;
  if (frameW !== undefined && (x < 4 || x + w > frameW - 4)) return false;
  if (frameH !== undefined && (y < 4 || y + h > frameH - 4)) return false;
  return true;
}

/**
 * Evaluate pure-TS CV predictions to distinguish real lifted card corners from
 * face-down patterned card backs, gripping hands, or frame-border background edges.
 */
export function evaluateCvPredictions(
  predictions: readonly CardPrediction[],
  mad: number,
  frameWidth?: number,
  frameHeight?: number
): CardGateFrameSignal {
  const plausible = predictions.filter((p) => isPlausibleCorner(p, frameWidth, frameHeight));
  const accepted = plausible.filter((p) => p.accepted && p.confidence >= 0.62);
  const shapeMatched = plausible.filter(
    (p) => !p.accepted && p.rankScore >= 0.5 && p.suitScore >= 0.55 && p.confidence >= 0.55
  );

  let maxConfidence = 0;
  for (const p of accepted) {
    if (p.confidence > maxConfidence) maxConfidence = p.confidence;
  }
  for (const p of shapeMatched) {
    if (p.confidence > maxConfidence) maxConfidence = p.confidence;
  }

  // Require either a confident accepted corner (>=0.62) or at least 2 shape-matched corners
  const hasCorner = accepted.length >= 1 || shapeMatched.length >= 2;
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
    if (signal.mad >= 2.2) {
      this.lastMotionMs = nowMs;
    }

    if (this.state === "watching") {
      const hadRecentMotion = nowMs - this.lastMotionMs <= 2000;
      if (signal.hasCorner && hadRecentMotion) {
        this.hitStreak++;
        const strongImmediate = signal.acceptedCount >= 1 && signal.maxConfidence >= 0.72;
        if (strongImmediate || this.hitStreak >= this.cfg.minHitsToStart) {
          this.state = "bursting";
          this.burstStartMs = nowMs;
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
        if (signal.score >= this.bestScore) {
          this.bestScore = signal.score;
          captureBest = true;
        }
      } else {
        this.dropFrames++;
      }

      const burstExpired = nowMs - this.burstStartMs >= this.cfg.burstWindowMs;
      const quickDrop = !signal.hasCorner && this.dropFrames >= 1;

      if (canTrigger && (burstExpired || quickDrop)) {
        this.state = "cooldown";
        this.lastTriggerMs = nowMs;
        this.hitStreak = 0;
        this.dropFrames = 0;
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
