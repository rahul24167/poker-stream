import { SUIT_UNICODE, createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import type { CardRecognizer } from "../cv/recognizer.js";
import type { Box, RgbaFrame } from "../cv/types.js";
import { CardCornerGate, evaluateCvPredictions, type CardGateFrameSignal, type CardGateStepResult } from "../vlm/cardGate.js";
import { RollingFrameBuffer } from "../vlm/frameBuffer.js";
import {
  DEFAULT_BROWSER_QUALITY_CONFIG,
  assessBrowserCropQuality,
  enhanceLowLightRgbaInPlace,
  type BrowserQualityMetrics,
} from "../vlm/frameQuality.js";
import {
  PeelMotionDetector,
  computeRoiRect,
  type MotionStepResult,
} from "../vlm/motion.js";
import type { VlmCardResult, VlmProvider } from "../vlm/types.js";
import { dispatchRecognitionRequest } from "./directRecognition.js";

export type MotionSensitivity = "sensitive" | "balanced" | "strict";

export interface RecognitionPayloadConfig {
  tableId: string;
  provider: VlmProvider;
  model: string;
  baseUrl: string;
  apiKey?: string;
  autoSendObs: boolean;
  autoSettle: boolean;
  cardGate: boolean;
}

export interface CameraTileElements {
  root: HTMLDivElement;
  canvas: HTMLCanvasElement;
  cropCanvas: HTMLCanvasElement;
  cropCaptionEl: HTMLSpanElement;
  statusBadge: HTMLSpanElement;
  fpsText: HTMLSpanElement;
  madText: HTMLSpanElement;
  cardsRow: HTMLDivElement;
  notesText: HTMLParagraphElement;
  roiBtn: HTMLButtonElement;
  clearRoiBtn: HTMLButtonElement;
  identifyBtn: HTMLButtonElement;
  resetBtn: HTMLButtonElement;
  freezeBtn: HTMLButtonElement;
  shadowSlider: HTMLInputElement;
  shadowValueEl: HTMLSpanElement;
  hwBrightSlider: HTMLInputElement;
  hwBrightValueEl: HTMLSpanElement;
  torchBtn: HTMLButtonElement;
}

export interface CapturedPreviewInfo {
  seatId: string;
  playerName: string;
  imageDataUrl: string;
  width: number;
  height: number;
  reason: string;
  capturedAt: string;
  cardsText: string;
  notes: string;
  statusKind: "idle" | "moving" | "reading" | "confirmed" | "error";
}

export interface CameraSessionCallbacks {
  getConfig: () => RecognitionPayloadConfig;
  getRecognizer: () => CardRecognizer | null;
  onRoiChange: (deviceId: string, roiNorm: [number, number, number, number] | null) => void;
  onResult: (seatId: string, cards: VlmCardResult[], durationMs?: number) => void;
  onError: (seatId: string, message: string) => void;
  onInspectCapture?: (info: CapturedPreviewInfo) => void;
  onCaptureUpdated?: (info: CapturedPreviewInfo) => void;
  onLightingChange?: (deviceId: string, shadowBoost: number, hwBrightness?: number) => void;
}

const DEFAULT_PEEL_ROI: [number, number, number, number] = [0.15, 0.35, 0.85, 0.98];

function isDuplicateVideoFrame(prev: RgbaFrame | null, curr: RgbaFrame): boolean {
  if (!prev || prev.width !== curr.width || prev.height !== curr.height) return false;
  const len = curr.data.length;
  const step = Math.max(4, Math.floor(len / 256) & ~3);
  for (let i = 0; i < len; i += step) {
    if (
      prev.data[i] !== curr.data[i] ||
      prev.data[i + 1] !== curr.data[i + 1] ||
      prev.data[i + 2] !== curr.data[i + 2]
    ) {
      return false;
    }
  }
  return true;
}

function cloneFrame(frame: RgbaFrame): RgbaFrame {
  return {
    width: frame.width,
    height: frame.height,
    data: new Uint8ClampedArray(frame.data),
  };
}

/**
 * Manages one live browser webcam seat: getUserMedia stream, ROI drawing,
 * motion + card-corner visibility gating, quality filtering, cropping, and
 * recognition API submission.
 */
export class BrowserCameraSession {
  public readonly deviceId: string;
  public readonly seatId: string;
  public readonly cameraId: string;
  public playerName: string;
  public deviceLabel: string;
  public roiNorm: [number, number, number, number] | null;

  public connected = false;
  public lastError: string | null = null;
  public cards: VlmCardResult[] = [];
  public fps = 0;

  private readonly cvCfg = createDefaultConfig();
  private readonly motionDetector = new PeelMotionDetector();
  private readonly cardGate = new CardCornerGate();
  private readonly frameBuffer = new RollingFrameBuffer(18, 1800);
  private readonly callbacks: CameraSessionCallbacks;
  private readonly ui: CameraTileElements;

  private readonly videoEl: HTMLVideoElement;
  private readonly workCanvas = document.createElement("canvas");
  private readonly workCtx = this.workCanvas.getContext("2d", { willReadFrequently: true })!;
  private readonly cropCanvas = document.createElement("canvas");
  private readonly cropCtx = this.cropCanvas.getContext("2d")!;
  private readonly cvCanvas = document.createElement("canvas");
  private readonly cvCtx = this.cvCanvas.getContext("2d", { willReadFrequently: true })!;
  private readonly stageCtx: CanvasRenderingContext2D;
  private readonly cropPreviewCtx: CanvasRenderingContext2D;

  private stream: MediaStream | null = null;
  private rafId: number | null = null;
  private isFrozen = false;
  private isIdentifying = false;
  private handEpoch = 0;
  private abortController: AbortController | null = null;
  private lastFrame: RgbaFrame | null = null;
  private prevMotionFrame: RgbaFrame | null = null;
  private bestCandidateFrame: RgbaFrame | null = null;
  private bestCandidateScore = -1;
  private lastFrameTime = performance.now();
  private lastMotionEvalMs = -Infinity;
  private lastCvEvalMs = -Infinity;
  private lastActivityMs = -Infinity;
  private peelEpisodeStartMs: number | null = null;
  private warmupUntilMs = 0;
  private warmupCompleted = false;
  private lastCardRoi: Box | null = null;
  private lastCapturedPreview: CapturedPreviewInfo | null = null;
  private shadowBoost = 0;
  private hwBrightness: number | undefined = undefined;
  private hasHwBrightness = false;
  private hasTorch = false;
  private torchOn = false;

  private isDrawingRoi = false;
  private dragStart: { x: number; y: number } | null = null;
  private dragCurrent: { x: number; y: number } | null = null;

  private lastMotionStep: MotionStepResult = {
    state: "idle",
    mad: 0,
    stillFrames: 0,
    settleTarget: this.motionDetector.cfg.settleFrames,
    shouldTrigger: false,
  };
  private lastGateStep: CardGateStepResult = {
    state: "watching",
    shouldTrigger: false,
    captureBest: false,
    resetBest: false,
    signal: {
      hasCorner: false,
      acceptedCount: 0,
      shapeCount: 0,
      candidateCount: 0,
      maxConfidence: 0,
      score: 0,
      mad: 0,
    },
  };

  constructor(
    opts: {
      deviceId: string;
      deviceLabel: string;
      seatId: string;
      cameraId: string;
      playerName: string;
      roiNorm: [number, number, number, number] | null;
      sensitivity: MotionSensitivity;
      shadowBoost?: number;
      hwBrightness?: number;
    },
    ui: CameraTileElements,
    callbacks: CameraSessionCallbacks
  ) {
    this.deviceId = opts.deviceId;
    this.deviceLabel = opts.deviceLabel;
    this.seatId = opts.seatId;
    this.cameraId = opts.cameraId;
    this.playerName = opts.playerName;
    this.roiNorm = opts.roiNorm ? [...opts.roiNorm] : [...DEFAULT_PEEL_ROI];
    this.shadowBoost = Math.max(0, Math.min(100, Math.round(opts.shadowBoost ?? 0)));
    this.hwBrightness = typeof opts.hwBrightness === "number" ? opts.hwBrightness : undefined;
    this.ui = ui;
    this.callbacks = callbacks;

    this.ui.shadowSlider.value = String(this.shadowBoost);
    this.ui.shadowValueEl.textContent = `${this.shadowBoost}%`;

    this.videoEl = document.createElement("video");
    this.videoEl.autoplay = true;
    this.videoEl.playsInline = true;
    this.videoEl.muted = true;

    this.stageCtx = ui.canvas.getContext("2d", { willReadFrequently: true })!;
    this.cropPreviewCtx = ui.cropCanvas.getContext("2d")!;

    this.applySensitivity(opts.sensitivity);
    this.bindUi();
    this.renderCards([]);
    this.setBadge("Connecting...", "reading");
  }

  public applySensitivity(level: MotionSensitivity): void {
    if (level === "sensitive") {
      this.motionDetector.cfg.motionStartMad = 2.6;
      this.motionDetector.cfg.motionStopMad = 2.2;
      this.motionDetector.cfg.minMotionFrames = 1;
      this.motionDetector.cfg.settleFrames = 3;
      this.motionDetector.cfg.settleMs = 180;
      this.motionDetector.cfg.minCooldownMs = 1500;
    } else if (level === "strict") {
      this.motionDetector.cfg.motionStartMad = 4.8;
      this.motionDetector.cfg.motionStopMad = 3.2;
      this.motionDetector.cfg.minMotionFrames = 2;
      this.motionDetector.cfg.settleFrames = 6;
      this.motionDetector.cfg.settleMs = 400;
      this.motionDetector.cfg.minCooldownMs = 3000;
    } else {
      this.motionDetector.cfg.motionStartMad = 3.6;
      this.motionDetector.cfg.motionStopMad = 2.8;
      this.motionDetector.cfg.minMotionFrames = 2;
      this.motionDetector.cfg.settleFrames = 4;
      this.motionDetector.cfg.settleMs = 250;
      this.motionDetector.cfg.minCooldownMs = 2000;
    }
  }

  public async start(): Promise<void> {
    this.stopStreamOnly();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: { exact: this.deviceId },
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      this.videoEl.srcObject = this.stream;
      await this.videoEl.play();
      await this.initHardwareLightingControls();
      this.connected = true;
      this.lastError = null;
      this.isFrozen = false;
      this.ui.freezeBtn.disabled = false;
      this.ui.freezeBtn.textContent = "Freeze";
      this.resetDetectors();
      this.setBadge("IDLE", "idle");
      this.ui.notesText.textContent = "Watching peel zone for card faces...";
      if (this.rafId === null) {
        this.rafId = requestAnimationFrame(() => this.loop());
      }
    } catch (err) {
      this.connected = false;
      const msg = err instanceof Error ? err.message : String(err);
      this.lastError = msg;
      this.setBadge("Error", "error");
      this.ui.notesText.textContent = `Camera blocked or unavailable: ${msg}`;
      throw err;
    }
  }

  public stop(): void {
    this.handEpoch++;
    this.abortController?.abort();
    this.abortController = null;
    this.stopStreamOnly();
    this.connected = false;
  }

  private getVideoTrack(): MediaStreamTrack | null {
    return this.stream?.getVideoTracks()?.[0] ?? null;
  }

  private async initHardwareLightingControls(): Promise<void> {
    this.hasTorch = false;
    this.torchOn = false;
    this.hasHwBrightness = false;

    this.ui.torchBtn.disabled = true;
    this.ui.torchBtn.classList.remove("active-mode");
    this.ui.torchBtn.textContent = "🔦 Flash";
    this.ui.torchBtn.title = "No LED flash on this camera — use Shadow Lift or Cam Bright";

    this.ui.hwBrightSlider.disabled = true;
    this.ui.hwBrightValueEl.textContent = "N/A";

    const track = this.getVideoTrack();
    if (!track || typeof track.getCapabilities !== "function") return;

    let caps: Record<string, unknown> = {};
    let curSettings: Record<string, unknown> = {};
    try {
      caps = (track.getCapabilities() ?? {}) as unknown as Record<string, unknown>;
      curSettings =
        typeof track.getSettings === "function"
          ? ((track.getSettings() ?? {}) as unknown as Record<string, unknown>)
          : {};
    } catch {
      return;
    }

    if (caps.torch === true) {
      this.hasTorch = true;
      this.ui.torchBtn.disabled = false;
      this.ui.torchBtn.title = "Toggle camera LED flashlight";
    }

    const brightCap = caps.brightness as
      | { min?: number; max?: number; step?: number }
      | undefined;
    if (
      brightCap &&
      typeof brightCap.min === "number" &&
      typeof brightCap.max === "number" &&
      brightCap.max > brightCap.min
    ) {
      this.hasHwBrightness = true;
      const step = typeof brightCap.step === "number" && brightCap.step > 0 ? brightCap.step : 1;
      const currentVal =
        typeof curSettings.brightness === "number" ? curSettings.brightness : brightCap.min;
      const desired =
        this.hwBrightness !== undefined
          ? Math.max(brightCap.min, Math.min(brightCap.max, this.hwBrightness))
          : currentVal;

      this.ui.hwBrightSlider.min = String(brightCap.min);
      this.ui.hwBrightSlider.max = String(brightCap.max);
      this.ui.hwBrightSlider.step = String(step);
      this.ui.hwBrightSlider.value = String(desired);
      this.ui.hwBrightSlider.disabled = false;
      this.ui.hwBrightValueEl.textContent = String(desired);

      if (this.hwBrightness !== undefined && desired !== currentVal) {
        await this.applyTrackConstraint({ brightness: desired });
      } else {
        this.hwBrightness = desired;
      }
    }
  }

  private async applyTrackConstraint(advancedEntry: Record<string, unknown>): Promise<boolean> {
    const track = this.getVideoTrack();
    if (!track || typeof track.applyConstraints !== "function") return false;
    try {
      await track.applyConstraints({
        advanced: [advancedEntry as MediaTrackConstraintSet],
      });
      return true;
    } catch {
      return false;
    }
  }

  private stopStreamOnly(): void {
    if (this.torchOn) {
      this.torchOn = false;
      void this.applyTrackConstraint({ torch: false });
    }
    this.hasTorch = false;
    this.hasHwBrightness = false;
    this.ui.torchBtn.disabled = true;
    this.ui.torchBtn.classList.remove("active-mode");
    this.ui.hwBrightSlider.disabled = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.videoEl.srcObject = null;
  }

  private resetDetectors(): void {
    this.bestCandidateFrame = null;
    this.bestCandidateScore = -1;
    this.prevMotionFrame = null;
    this.lastMotionEvalMs = -Infinity;
    this.lastCvEvalMs = -Infinity;
    this.lastActivityMs = -Infinity;
    this.peelEpisodeStartMs = null;
    this.warmupUntilMs = performance.now() + 1400;
    this.warmupCompleted = false;
    this.frameBuffer.clear();
    this.motionDetector.reset();
    this.cardGate.reset();
  }

  public resetHand(): void {
    this.handEpoch++;
    this.abortController?.abort();
    this.abortController = null;
    this.isIdentifying = false;
    this.ui.identifyBtn.disabled = !this.lastFrame;
    this.cards = [];
    this.lastCardRoi = null;
    this.lastCapturedPreview = null;
    this.cropPreviewCtx.clearRect(0, 0, this.ui.cropCanvas.width, this.ui.cropCanvas.height);
    this.ui.cropCanvas.classList.remove("has-capture");
    this.ui.cropCanvas.removeAttribute("title");
    this.setCropCaption("No peel yet", "");
    this.resetDetectors();
    this.renderCards([]);
    this.setBadge("IDLE", "idle");
    this.ui.notesText.textContent = "Seat reset. Ready for next card peel.";
    this.renderCanvas();
  }

  public setPlayerName(name: string): void {
    this.playerName = name.trim() || this.seatId;
    const titleEl = this.ui.root.querySelector(".seat-label");
    if (titleEl) {
      titleEl.textContent = this.playerName;
    }
    this.renderCanvas();
  }

  private bindUi(): void {
    this.ui.roiBtn.addEventListener("click", () => {
      this.isDrawingRoi = !this.isDrawingRoi;
      this.dragStart = null;
      this.dragCurrent = null;
      this.ui.roiBtn.classList.toggle("active-mode", this.isDrawingRoi);
      this.ui.roiBtn.textContent = this.isDrawingRoi ? "Drag Zone..." : "Set Zone";
    });

    this.ui.clearRoiBtn.addEventListener("click", () => {
      this.roiNorm = null;
      this.callbacks.onRoiChange(this.deviceId, null);
      this.resetDetectors();
      this.renderCanvas();
    });

    this.ui.identifyBtn.addEventListener("click", () => {
      void this.submitFrame("manual");
    });

    this.ui.resetBtn.addEventListener("click", () => {
      this.resetHand();
    });

    this.ui.freezeBtn.addEventListener("click", () => {
      this.isFrozen = !this.isFrozen;
      this.ui.freezeBtn.textContent = this.isFrozen ? "Resume" : "Freeze";
    });

    const canvasCoords = (ev: MouseEvent) => {
      const rect = this.ui.canvas.getBoundingClientRect();
      return {
        x: (ev.clientX - rect.left) * (this.ui.canvas.width / Math.max(1, rect.width)),
        y: (ev.clientY - rect.top) * (this.ui.canvas.height / Math.max(1, rect.height)),
      };
    };

    this.ui.canvas.addEventListener("mousedown", (ev) => {
      if (!this.isDrawingRoi) return;
      this.dragStart = canvasCoords(ev);
      this.dragCurrent = this.dragStart;
      this.renderCanvas();
    });

    window.addEventListener("mousemove", (ev) => {
      if (!this.isDrawingRoi || !this.dragStart) return;
      this.dragCurrent = canvasCoords(ev);
      this.renderCanvas();
    });

    window.addEventListener("mouseup", () => {
      if (!this.isDrawingRoi || !this.dragStart || !this.dragCurrent) return;
      const x0 = Math.max(0, Math.min(this.dragStart.x, this.dragCurrent.x));
      const y0 = Math.max(0, Math.min(this.dragStart.y, this.dragCurrent.y));
      const x1 = Math.min(this.ui.canvas.width, Math.max(this.dragStart.x, this.dragCurrent.x));
      const y1 = Math.min(this.ui.canvas.height, Math.max(this.dragStart.y, this.dragCurrent.y));

      if (x1 - x0 >= 32 && y1 - y0 >= 32) {
        this.roiNorm = [
          x0 / this.ui.canvas.width,
          y0 / this.ui.canvas.height,
          x1 / this.ui.canvas.width,
          y1 / this.ui.canvas.height,
        ];
        this.callbacks.onRoiChange(this.deviceId, this.roiNorm);
        this.resetDetectors();
      }
      this.isDrawingRoi = false;
      this.dragStart = null;
      this.dragCurrent = null;
      this.ui.roiBtn.classList.remove("active-mode");
      this.ui.roiBtn.textContent = "Set Zone";
      this.renderCanvas();
    });

    const inspectCapture = () => {
      if (!this.lastCapturedPreview) return;
      this.callbacks.onInspectCapture?.(this.lastCapturedPreview);
    };

    this.ui.cropCanvas.addEventListener("click", inspectCapture);
    this.ui.cropCanvas.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        inspectCapture();
      }
    });

    this.ui.shadowSlider.addEventListener("input", () => {
      const val = Number(this.ui.shadowSlider.value);
      this.shadowBoost = Number.isFinite(val) ? Math.max(0, Math.min(100, Math.round(val))) : 0;
      this.ui.shadowValueEl.textContent = `${this.shadowBoost}%`;
      this.callbacks.onLightingChange?.(this.deviceId, this.shadowBoost, this.hwBrightness);
      this.renderCanvas();
    });

    this.ui.hwBrightSlider.addEventListener("input", () => {
      if (!this.hasHwBrightness) return;
      const val = Number(this.ui.hwBrightSlider.value);
      if (!Number.isFinite(val)) return;
      this.hwBrightness = val;
      this.ui.hwBrightValueEl.textContent = String(val);
      this.callbacks.onLightingChange?.(this.deviceId, this.shadowBoost, val);
      void this.applyTrackConstraint({ brightness: val });
    });

    this.ui.torchBtn.addEventListener("click", () => {
      if (!this.hasTorch) return;
      const next = !this.torchOn;
      void this.applyTrackConstraint({ torch: next }).then((ok) => {
        if (!ok) {
          this.ui.notesText.textContent = "Camera rejected flashlight toggle.";
          return;
        }
        this.torchOn = next;
        this.ui.torchBtn.classList.toggle("active-mode", next);
        this.ui.torchBtn.textContent = next ? "🔦 Flash On" : "🔦 Flash";
      });
    });
  }

  private setBadge(label: string, kind: "idle" | "moving" | "reading" | "confirmed" | "error"): void {
    this.ui.statusBadge.textContent = label;
    this.ui.statusBadge.className = kind === "idle" ? "status-pill" : `status-pill ${kind}`;
  }

  private setCropCaption(label: string, stateClass: "" | "sent" | "error"): void {
    this.ui.cropCaptionEl.textContent = label;
    this.ui.cropCaptionEl.className = stateClass ? `crop-caption ${stateClass}` : "crop-caption";
  }

  private renderCaptureNotice(label: string, kind: "reading" | "empty" | "error"): void {
    this.ui.cardsRow.innerHTML = "";
    const span = document.createElement("span");
    span.className = `peel-state-pill ${kind}`;
    span.textContent = label;
    this.ui.cardsRow.appendChild(span);
  }

  private renderCards(cards: VlmCardResult[]): void {
    this.ui.cardsRow.innerHTML = "";
    if (cards.length === 0) {
      this.ui.cardsRow.innerHTML = `<span class="empty-cards">Waiting for peel...</span>`;
      return;
    }
    for (const c of cards) {
      const isRed = c.suit === "hearts" || c.suit === "diamonds";
      const pill = document.createElement("div");
      pill.className = `playing-card-pill seat-mini${isRed ? " red" : ""}`;
      pill.innerHTML = `<div class="face">${c.rank}${SUIT_UNICODE[c.suit]}</div><div class="meta">${Math.round(c.confidence * 100)}%</div>`;
      this.ui.cardsRow.appendChild(pill);
    }
  }

  private evaluateCardGate(
    frame: RgbaFrame,
    mad: number,
    nowMs: number,
    motionActive: boolean
  ): CardGateStepResult {
    const recognizer = this.callbacks.getRecognizer();
    if (!recognizer) return this.lastGateStep;

    const roi = computeRoiRect(frame.width, frame.height, this.roiNorm);
    const scale = Math.min(1, 560 / Math.max(roi.w, roi.h));
    const outW = Math.max(32, Math.round(roi.w * scale));
    const outH = Math.max(32, Math.round(roi.h * scale));

    if (this.cvCanvas.width !== outW || this.cvCanvas.height !== outH) {
      this.cvCanvas.width = outW;
      this.cvCanvas.height = outH;
    }
    this.cvCtx.drawImage(this.workCanvas, roi.x, roi.y, roi.w, roi.h, 0, 0, outW, outH);
    const imgData = this.cvCtx.getImageData(0, 0, outW, outH);
    if (this.shadowBoost > 0) {
      enhanceLowLightRgbaInPlace(imgData.data, this.shadowBoost);
    }
    const res = analyzeFrame({ width: outW, height: outH, data: imgData.data }, this.cvCfg, recognizer);
    const signal = evaluateCvPredictions(res.predictions, mad, outW, outH, motionActive);
    return this.cardGate.update(signal, nowMs, !this.isIdentifying && nowMs >= this.warmupUntilMs);
  }

  private loop(): void {
    if (!this.stream) return;
    if (!this.isFrozen && this.videoEl.readyState >= 2) {
      const vw = this.videoEl.videoWidth;
      const vh = this.videoEl.videoHeight;
      if (vw > 0 && vh > 0) {
        if (this.workCanvas.width !== vw || this.workCanvas.height !== vh) {
          this.workCanvas.width = vw;
          this.workCanvas.height = vh;
        }
        this.workCtx.drawImage(this.videoEl, 0, 0, vw, vh);
        const raw = this.workCtx.getImageData(0, 0, vw, vh);
        this.lastFrame = { width: vw, height: vh, data: raw.data };
        this.ui.identifyBtn.disabled = this.isIdentifying;

        const now = performance.now();
        const dt = now - this.lastFrameTime;
        this.lastFrameTime = now;
        if (dt > 0) {
          const inst = 1000 / dt;
          this.fps = this.fps > 0 ? this.fps * 0.85 + inst * 0.15 : inst;
          this.ui.fpsText.textContent = `${this.fps.toFixed(1)} FPS`;
        }

        const cfg = this.callbacks.getConfig();
        const useGate = cfg.cardGate && this.callbacks.getRecognizer() !== null;
        const isDup = isDuplicateVideoFrame(this.prevMotionFrame, this.lastFrame);
        const warmedUp = now >= this.warmupUntilMs;

        if (!warmedUp) {
          this.renderCanvas();
          if (!this.isIdentifying) {
            this.setBadge("Calibrating", "idle");
          }
        } else {
          if (!this.warmupCompleted) {
            this.warmupCompleted = true;
            this.motionDetector.reset();
            this.cardGate.reset();
            this.frameBuffer.clear();
            this.prevMotionFrame = cloneFrame(this.lastFrame);
            this.lastMotionStep = this.motionDetector.update(
              this.lastFrame,
              this.roiNorm,
              now,
              false
            );
          }

          if (!isDup || now - this.lastMotionEvalMs >= 90) {
            this.lastMotionEvalMs = now;
            if (!isDup) {
              this.prevMotionFrame = cloneFrame(this.lastFrame);
            }
            this.lastMotionStep = this.motionDetector.update(
              this.lastFrame,
              this.roiNorm,
              now,
              !this.isIdentifying && !useGate
            );
            this.ui.madText.textContent = `MAD ${this.lastMotionStep.mad.toFixed(1)}`;

            if (
              this.lastMotionStep.state === "moving" ||
              (Boolean(this.lastMotionStep.isForegroundMotion) &&
                this.lastMotionStep.mad >= this.motionDetector.cfg.motionStartMad)
            ) {
              this.lastActivityMs = now;
              if (this.peelEpisodeStartMs === null) {
                this.peelEpisodeStartMs = now;
              }
            } else if (
              (this.lastMotionStep.state === "idle" || this.lastMotionStep.state === "settled") &&
              !this.lastMotionStep.shouldTrigger
            ) {
              this.peelEpisodeStartMs = null;
            }

            if (
              !useGate &&
              (this.lastMotionStep.state === "idle" || this.lastMotionStep.state === "settled") &&
              !this.lastMotionStep.shouldTrigger
            ) {
              this.bestCandidateFrame = null;
              this.bestCandidateScore = -1;
            } else if (
              !useGate &&
              (this.lastMotionStep.state === "moving" ||
                this.lastMotionStep.state === "settling" ||
                this.lastMotionStep.shouldTrigger)
            ) {
              this.recordBestQualityCandidate(this.lastFrame);
            }
          }

          const motionActiveNow =
            this.lastMotionStep.state === "moving" ||
            (Boolean(this.lastMotionStep.isForegroundMotion) &&
              this.lastMotionStep.mad >= this.motionDetector.cfg.motionStopMad);

          const activePeel =
            this.lastMotionStep.state === "moving" ||
            this.lastMotionStep.state === "settling" ||
            this.lastGateStep.state === "bursting" ||
            now - this.lastActivityMs <= 1200;
          const cvIntervalMs = activePeel ? 35 : 110;
          let cvRanThisTick = false;

          if (useGate && (!isDup && now - this.lastCvEvalMs >= cvIntervalMs)) {
            this.lastCvEvalMs = now;
            cvRanThisTick = true;
            this.lastGateStep = this.evaluateCardGate(
              this.lastFrame,
              this.lastMotionStep.mad,
              now,
              motionActiveNow
            );
            if (this.lastGateStep.resetBest) {
              this.bestCandidateFrame = null;
              this.bestCandidateScore = -1;
            } else if (this.lastGateStep.captureBest) {
              this.recordBestQualityCandidate(this.lastFrame);
            }
          }

          if (!isDup || this.frameBuffer.size() === 0) {
            const roi = computeRoiRect(this.lastFrame.width, this.lastFrame.height, this.roiNorm);
            const quality = assessBrowserCropQuality(this.lastFrame, roi, this.getQualityConfig());
            const sig: CardGateFrameSignal | null = cvRanThisTick ? this.lastGateStep.signal : null;
            this.frameBuffer.push({
              frame: cloneFrame(this.lastFrame),
              timestampMs: now,
              mad: this.lastMotionStep.mad,
              bgDiffMad: this.lastMotionStep.bgDiffMad,
              changedFraction: this.lastMotionStep.changedFraction,
              quality,
              candidateCount: sig?.candidateCount ?? 0,
              acceptedCount: sig?.acceptedCount ?? 0,
              shapeCount: sig?.shapeCount ?? 0,
              cvScore: sig?.score ?? 0,
            });
          }

          if (!this.isIdentifying) {
            if (useGate && this.lastGateStep.state === "bursting") {
              this.setBadge("Card Visible", "moving");
            } else if (this.lastMotionStep.state === "moving") {
              this.setBadge("Movement", "moving");
            } else if (this.lastMotionStep.state === "settling") {
              this.setBadge("Capturing", "moving");
            } else if (this.cards.length > 0) {
              this.setBadge(
                this.cards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" "),
                "confirmed"
              );
            } else if (this.lastCapturedPreview) {
              this.setBadge(this.lastCapturedPreview.cardsText, "idle");
            } else {
              this.setBadge("IDLE", "idle");
            }
          }

          this.renderCanvas();

          if (useGate && this.lastGateStep.shouldTrigger && !this.isIdentifying) {
            const winStart = (this.peelEpisodeStartMs ?? now - 600) - 160;
            const buffered = this.frameBuffer.selectBestInWindow(winStart, now);
            const best = buffered?.entry.frame ?? this.bestCandidateFrame ?? this.lastFrame;
            this.lastGateStep = { ...this.lastGateStep, shouldTrigger: false };
            this.lastMotionStep = { ...this.lastMotionStep, shouldTrigger: false };
            this.peelEpisodeStartMs = null;
            this.bestCandidateFrame = null;
            this.bestCandidateScore = -1;
            void this.submitFrame("card visible", best);
          } else if (!useGate && cfg.autoSettle && this.lastMotionStep.shouldTrigger && !this.isIdentifying) {
            const winStart = (this.peelEpisodeStartMs ?? now - 900) - 160;
            const buffered = this.frameBuffer.selectBestInWindow(winStart, now);
            const best = buffered?.entry.frame ?? this.bestCandidateFrame ?? this.lastFrame;
            this.lastMotionStep = { ...this.lastMotionStep, shouldTrigger: false };
            this.peelEpisodeStartMs = null;
            this.bestCandidateFrame = null;
            this.bestCandidateScore = -1;
            void this.submitFrame("peel settled", best);
          }
        }
      }
    }
    this.rafId = requestAnimationFrame(() => this.loop());
  }

  private getQualityConfig() {
    if (this.shadowBoost <= 0) return DEFAULT_BROWSER_QUALITY_CONFIG;
    return {
      ...DEFAULT_BROWSER_QUALITY_CONFIG,
      minBrightness: Math.max(
        16,
        DEFAULT_BROWSER_QUALITY_CONFIG.minBrightness - Math.round(this.shadowBoost * 0.24)
      ),
    };
  }

  private recordBestQualityCandidate(frame: RgbaFrame): void {
    const roi = computeRoiRect(frame.width, frame.height, this.roiNorm);
    const q = assessBrowserCropQuality(frame, roi, this.getQualityConfig());
    if (q.overallScore > this.bestCandidateScore) {
      this.bestCandidateScore = q.overallScore;
      this.bestCandidateFrame = cloneFrame(frame);
    }
  }

  private captureCrop(frameOverride?: RgbaFrame): {
    base64: string;
    roi: Box;
    quality: BrowserQualityMetrics;
  } | null {
    const src = frameOverride ?? this.lastFrame;
    if (!src) return null;
    const roi = computeRoiRect(src.width, src.height, this.roiNorm);
    const quality = assessBrowserCropQuality(src, roi, this.getQualityConfig());

    const cfg = this.callbacks.getConfig();
    if (this.workCanvas.width !== src.width || this.workCanvas.height !== src.height) {
      this.workCanvas.width = src.width;
      this.workCanvas.height = src.height;
    }
    const imgData = this.workCtx.createImageData(src.width, src.height);
    imgData.data.set(src.data);
    this.workCtx.putImageData(imgData, 0, 0);

    const maxDim = cfg.provider === "ollama" ? 640 : 1280;
    const scale = Math.min(1, maxDim / Math.max(roi.w, roi.h));
    const outW = Math.max(1, Math.round(roi.w * scale));
    const outH = Math.max(1, Math.round(roi.h * scale));

    this.cropCanvas.width = outW;
    this.cropCanvas.height = outH;
    this.cropCtx.drawImage(this.workCanvas, roi.x, roi.y, roi.w, roi.h, 0, 0, outW, outH);
    if (this.shadowBoost > 0) {
      const cropImg = this.cropCtx.getImageData(0, 0, outW, outH);
      enhanceLowLightRgbaInPlace(cropImg.data, this.shadowBoost);
      this.cropCtx.putImageData(cropImg, 0, 0);
    }

    this.ui.cropCanvas.width = outW;
    this.ui.cropCanvas.height = outH;
    this.cropPreviewCtx.drawImage(this.cropCanvas, 0, 0);

    return {
      base64: this.cropCanvas.toDataURL("image/jpeg", 0.92),
      roi,
      quality,
    };
  }

  public async submitFrame(reason: string, frameOverride?: RgbaFrame): Promise<void> {
    if (this.isIdentifying) return;
    const captured = this.captureCrop(frameOverride);
    if (!captured) return;

    const capturedAt = new Date().toLocaleTimeString();
    const preview: CapturedPreviewInfo = {
      seatId: this.seatId,
      playerName: this.playerName,
      imageDataUrl: captured.base64,
      width: this.ui.cropCanvas.width,
      height: this.ui.cropCanvas.height,
      reason,
      capturedAt,
      cardsText: reason !== "manual" && !captured.quality.passed ? "Rejected" : "AI Reading...",
      notes:
        reason !== "manual" && !captured.quality.passed
          ? `Skipped poor frame (${captured.quality.rejectReason}).`
          : `Sending crop (${reason}) to ${this.callbacks.getConfig().provider}...`,
      statusKind: reason !== "manual" && !captured.quality.passed ? "idle" : "reading",
    };
    this.lastCapturedPreview = preview;
    this.ui.cropCanvas.classList.add("has-capture");
    this.ui.cropCanvas.title = "Click to view full captured frame";

    if (reason !== "manual" && !captured.quality.passed) {
      this.setBadge("Skipped", "idle");
      this.setCropCaption("Skipped (blur/dark)", "error");
      if (this.cards.length === 0) {
        this.renderCaptureNotice("Skipped poor frame — try holding clearer", "empty");
      }
      this.ui.notesText.textContent = preview.notes;
      return;
    }

    const cfg = this.callbacks.getConfig();
    const epochAtStart = this.handEpoch;
    const prevCards = this.cards;
    const controller = new AbortController();
    this.abortController = controller;
    this.isIdentifying = true;
    this.ui.identifyBtn.disabled = true;
    this.setBadge("Peel Captured", "reading");
    this.setCropCaption(`Sent to ${cfg.provider} · ${capturedAt}`, "sent");
    if (prevCards.length === 0) {
      this.renderCaptureNotice(`Peel captured · Reading with ${cfg.provider}...`, "reading");
    }
    this.ui.notesText.textContent = `Sent captured image (${reason}, ${preview.width}×${preview.height}) to ${cfg.provider}...`;

    try {
      const result = await dispatchRecognitionRequest({
        imageDataUrl: captured.base64,
        tableId: cfg.tableId,
        seatId: this.seatId,
        cameraId: this.cameraId,
        playerName: this.playerName,
        provider: cfg.provider,
        model: cfg.model,
        baseUrl: cfg.baseUrl,
        apiKey: cfg.apiKey,
        publishToOverlay: cfg.autoSendObs,
        signal: controller.signal,
      });
      if (epochAtStart !== this.handEpoch) return;

      const nextCards = result.cards;
      if (nextCards.length > 0) {
        const cardsLabel = nextCards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ");
        this.cards = nextCards;
        this.lastCardRoi = captured.roi;
        this.renderCards(nextCards);
        this.setBadge(cardsLabel, "confirmed");
        this.setCropCaption(`Sent · ${cardsLabel} (click)`, "sent");
        this.ui.notesText.textContent = result.notes || `Peel captured · ${cardsLabel} (${result.via}).`;
        preview.cardsText = cardsLabel;
        preview.notes = this.ui.notesText.textContent;
        preview.statusKind = "confirmed";
        this.callbacks.onCaptureUpdated?.(preview);
        this.callbacks.onResult(this.seatId, nextCards, result.durationMs);
      } else if (reason !== "manual" && prevCards.length > 0) {
        const cardsLabel = prevCards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ");
        this.cards = prevCards;
        this.renderCards(prevCards);
        this.setBadge(cardsLabel, "confirmed");
        this.setCropCaption(`Sent · ${cardsLabel} (click)`, "sent");
        this.ui.notesText.textContent = "Cards laid down · Preserving seat hand until Reset.";
        preview.cardsText = cardsLabel;
        preview.notes = this.ui.notesText.textContent;
        preview.statusKind = "confirmed";
        this.callbacks.onCaptureUpdated?.(preview);
      } else {
        this.cards = [];
        this.lastCardRoi = null;
        this.renderCaptureNotice("Peel captured · No card readable", "empty");
        this.setBadge("Peel Captured", "idle");
        this.setCropCaption("Sent · No card (click)", "sent");
        this.ui.notesText.textContent =
          result.notes || "Peel captured, but AI found no readable card face in this image.";
        preview.cardsText = "Peel Captured (0 cards)";
        preview.notes = this.ui.notesText.textContent;
        preview.statusKind = "idle";
        this.callbacks.onCaptureUpdated?.(preview);
      }
      this.renderCanvas();
    } catch (err) {
      if (epochAtStart !== this.handEpoch || (err instanceof DOMException && err.name === "AbortError")) {
        return;
      }
      const msg = err instanceof Error ? err.message : String(err);
      this.setBadge("AI Error", "error");
      this.setCropCaption("Captured · AI error (click)", "error");
      if (prevCards.length === 0) {
        this.renderCaptureNotice("Peel captured · AI request failed", "error");
      }
      this.ui.notesText.textContent = `Error: ${msg}`;
      preview.cardsText = "AI Error";
      preview.notes = `Error: ${msg}`;
      preview.statusKind = "error";
      this.callbacks.onCaptureUpdated?.(preview);
      this.callbacks.onError(this.seatId, msg);
    } finally {
      if (this.abortController === controller) {
        this.abortController = null;
        this.isIdentifying = false;
        this.ui.identifyBtn.disabled = !this.lastFrame;
      }
    }
  }

  private renderCanvas(): void {
    const frame = this.lastFrame;
    if (!frame) return;
    if (this.ui.canvas.width !== frame.width || this.ui.canvas.height !== frame.height) {
      this.ui.canvas.width = frame.width;
      this.ui.canvas.height = frame.height;
    }
    const imgData = this.stageCtx.createImageData(frame.width, frame.height);
    imgData.data.set(frame.data);
    if (this.shadowBoost > 0) {
      enhanceLowLightRgbaInPlace(imgData.data, this.shadowBoost);
    }
    this.stageCtx.putImageData(imgData, 0, 0);

    if (this.roiNorm !== null) {
      const [rx0, ry0, rx1, ry1] = this.roiNorm;
      const x = rx0 * frame.width;
      const y = ry0 * frame.height;
      const w = (rx1 - rx0) * frame.width;
      const h = (ry1 - ry0) * frame.height;
      this.stageCtx.save();
      this.stageCtx.strokeStyle = "rgba(56, 189, 248, 0.92)";
      this.stageCtx.lineWidth = 2.5;
      this.stageCtx.setLineDash([8, 6]);
      this.stageCtx.strokeRect(x, y, w, h);
      this.stageCtx.fillStyle = "rgba(56, 189, 248, 0.92)";
      this.stageCtx.font = "600 13px Inter, system-ui, sans-serif";
      this.stageCtx.fillText(`${this.playerName} · PEEL ZONE`, x + 8, Math.max(18, y + 18));
      this.stageCtx.restore();
    }

    if (this.isDrawingRoi && this.dragStart && this.dragCurrent) {
      const x = Math.min(this.dragStart.x, this.dragCurrent.x);
      const y = Math.min(this.dragStart.y, this.dragCurrent.y);
      const w = Math.abs(this.dragCurrent.x - this.dragStart.x);
      const h = Math.abs(this.dragCurrent.y - this.dragStart.y);
      this.stageCtx.save();
      this.stageCtx.strokeStyle = "#f59e0b";
      this.stageCtx.fillStyle = "rgba(245, 158, 11, 0.14)";
      this.stageCtx.lineWidth = 2.5;
      this.stageCtx.fillRect(x, y, w, h);
      this.stageCtx.strokeRect(x, y, w, h);
      this.stageCtx.restore();
    }

    if (this.cards.length > 0 && this.lastCardRoi) {
      const label = this.cards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ");
      this.stageCtx.save();
      this.stageCtx.strokeStyle = "#22c55e";
      this.stageCtx.lineWidth = 3;
      this.stageCtx.strokeRect(
        this.lastCardRoi.x,
        this.lastCardRoi.y,
        this.lastCardRoi.w,
        this.lastCardRoi.h
      );
      this.stageCtx.fillStyle = "rgba(12, 16, 23, 0.85)";
      this.stageCtx.fillRect(this.lastCardRoi.x, Math.max(0, this.lastCardRoi.y - 24), 110, 22);
      this.stageCtx.fillStyle = "#4ade80";
      this.stageCtx.font = "bold 14px Inter, system-ui, sans-serif";
      this.stageCtx.fillText(label, this.lastCardRoi.x + 6, Math.max(16, this.lastCardRoi.y - 8));
      this.stageCtx.restore();
    }
  }
}
