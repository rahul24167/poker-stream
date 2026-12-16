import type { Box } from "../cv/types.js";

export type MotionState = "idle" | "moving" | "settling" | "settled";

export interface MotionConfig {
  /** Mean luma diff (0..255) above which a frame counts as active hand/card movement. */
  motionStartMad: number;
  /** Mean luma diff (0..255) below which a frame counts as settled/still. */
  motionStopMad: number;
  /** Consecutive motion frames required to enter moving state (rejects 1-frame flicker). */
  minMotionFrames?: number;
  /** Number of consecutive still frames after movement before triggering AI identification. */
  settleFrames: number;
  /** Minimum elapsed still duration (ms) before triggering, independent of camera FPS. */
  settleMs?: number;
  /** Minimum delay (ms) between automatic AI triggers. */
  minCooldownMs: number;
  /** Downsampled probe grid dimensions inside the Peel Zone. */
  gridW: number;
  gridH: number;
}

export interface MotionStepResult {
  state: MotionState;
  mad: number;
  bgDiffMad?: number;
  changedFraction?: number;
  noiseFloorMad?: number;
  isForegroundMotion?: boolean;
  stillFrames: number;
  settleTarget: number;
  shouldTrigger: boolean;
}

export function createDefaultMotionConfig(): MotionConfig {
  return {
    motionStartMad: 3.6,
    motionStopMad: 2.9,
    minMotionFrames: 2,
    settleFrames: 5,
    settleMs: 350,
    minCooldownMs: 2500,
    gridW: 48,
    gridH: 36,
  };
}

/** Convert normalized [x0, y0, x1, y1] ROI into clamped pixel Box. */
export function computeRoiRect(
  frameW: number,
  frameH: number,
  roiNorm: [number, number, number, number] | null
): Box {
  if (!roiNorm) {
    return { x: 0, y: 0, w: frameW, h: frameH };
  }
  const x0 = Math.max(0, Math.min(frameW - 1, Math.floor(roiNorm[0] * frameW)));
  const y0 = Math.max(0, Math.min(frameH - 1, Math.floor(roiNorm[1] * frameH)));
  const x1 = Math.max(x0 + 1, Math.min(frameW, Math.ceil(roiNorm[2] * frameW)));
  const y1 = Math.max(y0 + 1, Math.min(frameH, Math.ceil(roiNorm[3] * frameH)));
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}

/**
 * Pure TypeScript peel-motion & settle detector.
 * Samples a lightweight luma grid inside the Peel Zone (O(gridW * gridH) per frame)
 * and emits `shouldTrigger: true` once motion rises and settles cleanly.
 */
export class PeelMotionDetector {
  private prevGrid: Float32Array | null = null;
  private bgGrid: Float32Array | null = null;
  private noiseFloorMad = 0.8;
  private prevRoiKey = "";
  private hadMotionSinceTrigger = false;
  private motionFrames = 0;
  private deadbandFrames = 0;
  private stillFrames = 0;
  private settleStartMs: number | null = null;
  private lastTriggerMs = -Infinity;
  private state: MotionState = "idle";

  constructor(public readonly cfg: MotionConfig = createDefaultMotionConfig()) {}

  public reset(): void {
    this.prevGrid = null;
    this.bgGrid = null;
    this.noiseFloorMad = 0.8;
    this.prevRoiKey = "";
    this.hadMotionSinceTrigger = false;
    this.motionFrames = 0;
    this.deadbandFrames = 0;
    this.stillFrames = 0;
    this.settleStartMs = null;
    this.lastTriggerMs = -Infinity;
    this.state = "idle";
  }

  public update(
    frame: { width: number; height: number; data: Uint8Array | Uint8ClampedArray },
    roiNorm: [number, number, number, number] | null,
    nowMs: number,
    canTrigger = true
  ): MotionStepResult {
    const roi = computeRoiRect(frame.width, frame.height, roiNorm);
    const roiKey = `${frame.width}x${frame.height}:${roi.x},${roi.y},${roi.w},${roi.h}`;
    const gridLen = this.cfg.gridW * this.cfg.gridH;
    const currGrid = new Float32Array(gridLen);

    for (let gy = 0; gy < this.cfg.gridH; gy++) {
      const sy = Math.min(
        frame.height - 1,
        roi.y + Math.floor(((gy + 0.5) * roi.h) / this.cfg.gridH)
      );
      const rowOff = sy * frame.width;
      for (let gx = 0; gx < this.cfg.gridW; gx++) {
        const sx = Math.min(
          frame.width - 1,
          roi.x + Math.floor(((gx + 0.5) * roi.w) / this.cfg.gridW)
        );
        const p = (rowOff + sx) * 4;
        currGrid[gy * this.cfg.gridW + gx] =
          0.299 * frame.data[p] + 0.587 * frame.data[p + 1] + 0.114 * frame.data[p + 2];
      }
    }

    if (this.prevGrid === null || this.bgGrid === null || this.prevRoiKey !== roiKey) {
      this.prevGrid = currGrid;
      this.bgGrid = new Float32Array(currGrid);
      this.noiseFloorMad = 0.8;
      this.prevRoiKey = roiKey;
      this.hadMotionSinceTrigger = false;
      this.motionFrames = 0;
      this.deadbandFrames = 0;
      this.stillFrames = 0;
      this.settleStartMs = null;
      this.state = "idle";
      return {
        state: this.state,
        mad: 0,
        bgDiffMad: 0,
        changedFraction: 0,
        noiseFloorMad: this.noiseFloorMad,
        isForegroundMotion: false,
        stillFrames: 0,
        settleTarget: this.cfg.settleFrames,
        shouldTrigger: false,
      };
    }

    let diffSum = 0;
    let bgDiffSum = 0;
    let changedCells = 0;
    for (let i = 0; i < gridLen; i++) {
      diffSum += Math.abs(currGrid[i] - this.prevGrid[i]);
      const bgD = Math.abs(currGrid[i] - this.bgGrid[i]);
      bgDiffSum += bgD;
      if (bgD >= 15) changedCells++;
    }
    const mad = diffSum / gridLen;
    const bgDiffMad = bgDiffSum / gridLen;
    const changedFraction = changedCells / gridLen;
    this.prevGrid = currGrid;

    const effectiveStartMad = Math.max(
      this.cfg.motionStartMad,
      Math.min(5.2, this.noiseFloorMad * 1.65)
    );
    const effectiveStopMad = Math.max(
      this.cfg.motionStopMad,
      Math.min(4.0, this.noiseFloorMad * 1.35)
    );
    const isForegroundMotion = changedFraction >= 0.045 || bgDiffMad >= 3.0;

    const minMotionFrames = Math.max(1, this.cfg.minMotionFrames ?? 1);
    const settleMs = Math.max(0, this.cfg.settleMs ?? 0);
    let shouldTrigger = false;

    if (mad >= effectiveStartMad && (isForegroundMotion || this.hadMotionSinceTrigger)) {
      this.motionFrames++;
      this.deadbandFrames = 0;
      this.stillFrames = 0;
      this.settleStartMs = null;
      if (this.motionFrames >= minMotionFrames || mad >= effectiveStartMad * 1.8) {
        this.hadMotionSinceTrigger = true;
        this.state = "moving";
      }
    } else if (mad <= effectiveStopMad) {
      this.deadbandFrames = 0;
      if (this.hadMotionSinceTrigger) {
        if (this.settleStartMs === null) {
          this.settleStartMs = nowMs;
        }
        this.stillFrames++;
        const settledElapsedMs = nowMs - this.settleStartMs;
        if (
          canTrigger &&
          this.stillFrames >= this.cfg.settleFrames &&
          settledElapsedMs >= settleMs &&
          nowMs - this.lastTriggerMs >= this.cfg.minCooldownMs
        ) {
          this.hadMotionSinceTrigger = false;
          this.motionFrames = 0;
          this.stillFrames = 0;
          this.settleStartMs = null;
          this.lastTriggerMs = nowMs;
          this.state = "settled";
          shouldTrigger = true;
          // Refresh background baseline after trigger so slow resting shifts stay clean
          this.bgGrid = new Float32Array(currGrid);
        } else {
          this.state = "settling";
        }
      } else {
        this.motionFrames = 0;
        this.settleStartMs = null;
        this.state = Number.isFinite(this.lastTriggerMs) ? "settled" : "idle";
        this.noiseFloorMad = 0.88 * this.noiseFloorMad + 0.12 * mad;
        for (let i = 0; i < gridLen; i++) {
          this.bgGrid[i] = 0.88 * this.bgGrid[i] + 0.12 * currGrid[i];
        }
      }
    } else if (this.hadMotionSinceTrigger) {
      // Allow up to 3 minor hand-tremor frames in the deadband without erasing settle progress.
      this.deadbandFrames++;
      if (this.deadbandFrames >= 4) {
        this.stillFrames = 0;
        this.settleStartMs = null;
        this.state = "moving";
      } else {
        this.state = "settling";
      }
    } else {
      this.motionFrames = 0;
      this.deadbandFrames = 0;
      if (mad < effectiveStartMad) {
        this.noiseFloorMad = 0.9 * this.noiseFloorMad + 0.1 * mad;
        for (let i = 0; i < gridLen; i++) {
          this.bgGrid[i] = 0.9 * this.bgGrid[i] + 0.1 * currGrid[i];
        }
      }
    }

    return {
      state: this.state,
      mad,
      bgDiffMad,
      changedFraction,
      noiseFloorMad: this.noiseFloorMad,
      isForegroundMotion,
      stillFrames: this.stillFrames,
      settleTarget: this.cfg.settleFrames,
      shouldTrigger,
    };
  }
}
