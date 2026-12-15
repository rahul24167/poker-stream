import { SUIT_UNICODE, createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import type { Box, TemplatePayload } from "../cv/types.js";
import {
  CardCornerGate,
  evaluateCvPredictions,
  type CardGateStepResult,
} from "../vlm/cardGate.js";
import { PeelMotionDetector, computeRoiRect, type MotionStepResult } from "../vlm/motion.js";
import {
  createDefaultOverlayConfig,
  type OverlayConfig,
  type OverlayControlSnapshot,
  type OverlayPosition,
} from "../vlm/overlayTypes.js";
import type {
  VlmCardResult,
  VlmConfigSummary,
  VlmIdentifyResponse,
  VlmProvider,
} from "../vlm/types.js";

const STORAGE_KEY = "poker-stream:vlm-settings:v1";

interface SavedSettings {
  provider: VlmProvider;
  models: Partial<Record<VlmProvider, string>>;
  baseUrls: Partial<Record<VlmProvider, string>>;
  roiNorm: [number, number, number, number] | null;
  autoSettle: boolean;
  cardGate: boolean;
  autoSendObs: boolean;
  obsConfig: OverlayConfig;
  sensitivity: "sensitive" | "balanced" | "strict";
  rememberKey: boolean;
  apiKeys?: Partial<Record<VlmProvider, string>>;
}

// DOM elements
const cameraSelect = document.getElementById("cameraSelect") as HTMLSelectElement;
const toggleCameraBtn = document.getElementById("toggleCameraBtn") as HTMLButtonElement;
const imageInput = document.getElementById("imageInput") as HTMLInputElement;
const identifyNowBtn = document.getElementById("identifyNowBtn") as HTMLButtonElement;
const freezeBtn = document.getElementById("freezeBtn") as HTMLButtonElement;
const resetHandBtn = document.getElementById("resetHandBtn") as HTMLButtonElement;
const drawRoiBtn = document.getElementById("drawRoiBtn") as HTMLButtonElement;
const clearRoiBtn = document.getElementById("clearRoiBtn") as HTMLButtonElement;
const autoSettleEl = document.getElementById("autoSettleEl") as HTMLInputElement;
const cardGateEl = document.getElementById("cardGateEl") as HTMLInputElement;

const mainCanvas = document.getElementById("mainCanvas") as HTMLCanvasElement;
const ctx = mainCanvas.getContext("2d", { willReadFrequently: true })!;
const videoEl = document.getElementById("videoEl") as HTMLVideoElement;
const emptyHint = document.getElementById("emptyHint") as HTMLDivElement;

const fpsReadout = document.getElementById("fpsReadout") as HTMLSpanElement;
const motionReadout = document.getElementById("motionReadout") as HTMLSpanElement;
const aiMsReadout = document.getElementById("aiMsReadout") as HTMLSpanElement;
const providerReadout = document.getElementById("providerReadout") as HTMLSpanElement;

const handStateBadge = document.getElementById("handStateBadge") as HTMLSpanElement;
const aiStatusMsg = document.getElementById("aiStatusMsg") as HTMLParagraphElement;
const confirmedCardsEl = document.getElementById("confirmedCards") as HTMLDivElement;

const obsViewersBadge = document.getElementById("obsViewersBadge") as HTMLSpanElement;
const obsBroadcastStatus = document.getElementById("obsBroadcastStatus") as HTMLParagraphElement;
const autoSendObsEl = document.getElementById("autoSendObsEl") as HTMLInputElement;
const sendObsBtn = document.getElementById("sendObsBtn") as HTMLButtonElement;
const clearObsBtn = document.getElementById("clearObsBtn") as HTMLButtonElement;
const copyObsUrlBtn = document.getElementById("copyObsUrlBtn") as HTMLButtonElement;
const obsPlayerNameEl = document.getElementById("obsPlayerName") as HTMLInputElement;
const obsDelaySecEl = document.getElementById("obsDelaySec") as HTMLInputElement;
const obsScaleEl = document.getElementById("obsScale") as HTMLSelectElement;
const obsPositionEl = document.getElementById("obsPosition") as HTMLSelectElement;
const obsFourColorEl = document.getElementById("obsFourColor") as HTMLInputElement;
const obsShowBacksEl = document.getElementById("obsShowBacks") as HTMLInputElement;
const obsCopyHint = document.getElementById("obsCopyHint") as HTMLDivElement;

const cropDimsLabel = document.getElementById("cropDimsLabel") as HTMLSpanElement;
const motionMeterBar = document.getElementById("motionMeterBar") as HTMLDivElement;
const motionMadText = document.getElementById("motionMadText") as HTMLSpanElement;
const cropPreviewCanvas = document.getElementById("cropPreviewCanvas") as HTMLCanvasElement;
const cropPreviewCtx = cropPreviewCanvas.getContext("2d")!;
const cropEmptyHint = document.getElementById("cropEmptyHint") as HTMLDivElement;

const vlmProviderEl = document.getElementById("vlmProvider") as HTMLSelectElement;
const vlmModelEl = document.getElementById("vlmModel") as HTMLInputElement;
const vlmBaseUrlEl = document.getElementById("vlmBaseUrl") as HTMLInputElement;
const vlmApiKeyEl = document.getElementById("vlmApiKey") as HTMLInputElement;
const motionSensitivityEl = document.getElementById("motionSensitivity") as HTMLSelectElement;
const rememberKeyEl = document.getElementById("rememberKeyEl") as HTMLInputElement;
const vlmConfigHint = document.getElementById("vlmConfigHint") as HTMLDivElement;

// Scratch offscreen canvases
const workCanvas = document.createElement("canvas");
const workCtx = workCanvas.getContext("2d", { willReadFrequently: true })!;
const cropCanvas = document.createElement("canvas");
const cropCtx = cropCanvas.getContext("2d")!;
const cvCanvas = document.createElement("canvas");
const cvCtx = cvCanvas.getContext("2d", { willReadFrequently: true })!;

const cvCfg = createDefaultConfig();
let cvRecognizer: CardRecognizer | null = null;
const motionDetector = new PeelMotionDetector();
const cardGate = new CardCornerGate();

let serverConfig: VlmConfigSummary | null = null;
let settings: SavedSettings = loadSettings();
let activeStream: MediaStream | null = null;
let rafId: number | null = null;
let isFrozen = false;
let lastFrameRgba: { width: number; height: number; data: Uint8ClampedArray } | null = null;
let lastFrameTime = performance.now();
let smoothedFps = 0;

let isDrawingRoiMode = false;
let dragStart: { x: number; y: number } | null = null;
let dragCurrent: { x: number; y: number } | null = null;

let handEpoch = 0;
let isIdentifying = false;
let activeAbortController: AbortController | null = null;
let lastCards: VlmCardResult[] = [];
let lastCardRoi: Box | null = null;
let bestSettleFrame: { width: number; height: number; data: Uint8ClampedArray } | null = null;
let bestSettleMad = Infinity;
let prevMotionFrame: { width: number; height: number; data: Uint8ClampedArray } | null = null;
let lastMotionEvalMs = -Infinity;
let lastCvEvalMs = -Infinity;
let latestOverlaySnap: OverlayControlSnapshot | null = null;
let obsCountdownTimer: number | null = null;
let lastMotionStep: MotionStepResult = {
  state: "idle",
  mad: 0,
  stillFrames: 0,
  settleTarget: motionDetector.cfg.settleFrames,
  shouldTrigger: false,
};
let lastGateStep: CardGateStepResult = {
  state: "watching",
  shouldTrigger: false,
  captureBest: false,
  resetBest: false,
  signal: { hasCorner: false, acceptedCount: 0, shapeCount: 0, maxConfidence: 0, score: 0, mad: 0 },
};

function loadSettings(): SavedSettings {
  const defaultObs = createDefaultOverlayConfig();
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SavedSettings>;
      return {
        provider:
          parsed.provider === "gemini" || parsed.provider === "ollama" || parsed.provider === "openai"
            ? parsed.provider
            : "gemini",
        models: parsed.models ?? {},
        baseUrls: parsed.baseUrls ?? {},
        roiNorm: Array.isArray(parsed.roiNorm) && parsed.roiNorm.length === 4 ? parsed.roiNorm : null,
        autoSettle: parsed.autoSettle ?? true,
        cardGate: parsed.cardGate ?? true,
        autoSendObs: parsed.autoSendObs ?? true,
        obsConfig: { ...defaultObs, ...(parsed.obsConfig ?? {}) },
        sensitivity:
          parsed.sensitivity === "sensitive" ||
          parsed.sensitivity === "balanced" ||
          parsed.sensitivity === "strict"
            ? parsed.sensitivity
            : "balanced",
        rememberKey: Boolean(parsed.rememberKey),
        apiKeys: parsed.rememberKey ? parsed.apiKeys ?? {} : {},
      };
    }
  } catch {
    // Ignore corrupt localStorage
  }
  return {
    provider: "gemini",
    models: {},
    baseUrls: {},
    roiNorm: null,
    autoSettle: true,
    cardGate: true,
    autoSendObs: true,
    obsConfig: defaultObs,
    sensitivity: "balanced",
    rememberKey: false,
    apiKeys: {},
  };
}

function saveSettings(): void {
  const toSave: SavedSettings = {
    ...settings,
    apiKeys: settings.rememberKey ? settings.apiKeys : {},
  };
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(toSave));
  } catch {
    // Ignore storage quota errors
  }
}

function applyMotionSensitivity(level: "sensitive" | "balanced" | "strict"): void {
  if (level === "sensitive") {
    motionDetector.cfg.motionStartMad = 2.8;
    motionDetector.cfg.motionStopMad = 2.4;
    motionDetector.cfg.minMotionFrames = 1;
    motionDetector.cfg.settleFrames = 4;
    motionDetector.cfg.settleMs = 280;
    motionDetector.cfg.minCooldownMs = 2000;
  } else if (level === "strict") {
    motionDetector.cfg.motionStartMad = 5.0;
    motionDetector.cfg.motionStopMad = 3.3;
    motionDetector.cfg.minMotionFrames = 2;
    motionDetector.cfg.settleFrames = 7;
    motionDetector.cfg.settleMs = 500;
    motionDetector.cfg.minCooldownMs = 3500;
  } else {
    motionDetector.cfg.motionStartMad = 3.6;
    motionDetector.cfg.motionStopMad = 2.9;
    motionDetector.cfg.minMotionFrames = 2;
    motionDetector.cfg.settleFrames = 5;
    motionDetector.cfg.settleMs = 350;
    motionDetector.cfg.minCooldownMs = 2500;
  }
}

function syncProviderInputs(): void {
  const provider = settings.provider;
  vlmProviderEl.value = provider;

  const defaults = serverConfig?.providers[provider];
  vlmModelEl.value = settings.models[provider] ?? defaults?.defaultModel ?? "";
  vlmModelEl.placeholder = defaults?.defaultModel ?? "";

  vlmBaseUrlEl.value = settings.baseUrls[provider] ?? defaults?.defaultBaseUrl ?? "";
  vlmBaseUrlEl.placeholder = defaults?.defaultBaseUrl ?? "";

  vlmApiKeyEl.value = settings.rememberKey ? settings.apiKeys?.[provider] ?? "" : "";

  const hasEnvKey =
    (provider === "gemini" && serverConfig?.hasGeminiKey) ||
    (provider === "openai" && serverConfig?.hasOpenaiKey);

  if (provider === "ollama") {
    vlmApiKeyEl.placeholder = "Not needed for local Ollama";
    vlmConfigHint.textContent = "Local Ollama: ensure your multimodal model is pulled.";
    vlmConfigHint.className = "cal-status";
  } else if (hasEnvKey) {
    vlmApiKeyEl.placeholder = "Using server environment API key";
    vlmConfigHint.textContent = "Server API key detected in environment.";
    vlmConfigHint.className = "cal-status";
  } else if (vlmApiKeyEl.value.trim()) {
    vlmConfigHint.textContent = "Using browser-entered API key.";
    vlmConfigHint.className = "cal-status";
  } else if (provider === "openai" && /localhost|127\.0\.0\.1/.test(vlmBaseUrlEl.value)) {
    vlmApiKeyEl.placeholder = "Optional for local OpenAI-compatible server";
    vlmConfigHint.textContent = "Local OpenAI-compatible endpoint configured.";
    vlmConfigHint.className = "cal-status";
  } else {
    vlmApiKeyEl.placeholder = "Paste API key (or set in server env)";
    vlmConfigHint.textContent = "Enter an API key or set it in server environment.";
    vlmConfigHint.className = "cal-status error";
  }

  providerReadout.textContent = `Provider: ${provider} (${vlmModelEl.value || "default"})`;
}

function setBadge(label: string, kind: "idle" | "moving" | "reading" | "confirmed" | "error"): void {
  handStateBadge.textContent = label;
  handStateBadge.className = kind === "idle" ? "status-pill" : `status-pill ${kind}`;
}

function renderIdentifiedCards(cards: VlmCardResult[]): void {
  sendObsBtn.disabled = cards.length === 0;
  confirmedCardsEl.innerHTML = "";
  if (cards.length === 0) {
    confirmedCardsEl.innerHTML = `<div class="empty-cards">Waiting for card peel...</div>`;
    return;
  }

  for (const c of cards) {
    const isRed = c.suit === "hearts" || c.suit === "diamonds";
    const pill = document.createElement("div");
    pill.className = `playing-card-pill${isRed ? " red" : ""}`;
    const sym = SUIT_UNICODE[c.suit];
    pill.innerHTML = `<div class="face">${c.rank}${sym}</div><div class="meta">${Math.round(c.confidence * 100)}% AI</div>`;
    confirmedCardsEl.appendChild(pill);
  }
}

function renderObsStatus(snap: OverlayControlSnapshot): void {
  latestOverlaySnap = snap;
  const count = snap.clientsConnected;
  obsViewersBadge.textContent = `${count} OBS`;
  obsViewersBadge.className = count > 0 ? "status-pill confirmed" : "status-pill";

  const onAirText =
    snap.displayed.seats && snap.displayed.seats.length > 0
      ? snap.displayed.seats
          .map((s) => {
            const seatCards =
              s.cards.length > 0
                ? s.cards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ")
                : "Backs";
            return `${s.playerName}: ${seatCards}`;
          })
          .join(" | ")
      : snap.displayed.cards.length > 0
        ? snap.displayed.cards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ")
        : snap.displayed.config.showFoldedBacks
          ? "Card Backs"
          : "Hidden";

  const delayPart = `${snap.displayed.config.delaySec}s delay`;
  let queuePart = "";
  if (snap.displayed.pendingCount > 0 && snap.displayed.nextDeliverAt !== null) {
    const remainSec = Math.max(0, Math.ceil((snap.displayed.nextDeliverAt - Date.now()) / 1000));
    queuePart = ` · Queued (${remainSec}s)`;
    if (obsCountdownTimer === null) {
      obsCountdownTimer = window.setInterval(() => {
        if (latestOverlaySnap && latestOverlaySnap.displayed.pendingCount > 0) {
          renderObsStatus(latestOverlaySnap);
        } else if (obsCountdownTimer !== null) {
          clearInterval(obsCountdownTimer);
          obsCountdownTimer = null;
        }
      }, 500);
    }
  } else if (obsCountdownTimer !== null) {
    clearInterval(obsCountdownTimer);
    obsCountdownTimer = null;
  }

  obsBroadcastStatus.textContent = `On Air: ${onAirText} · ${delayPart}${queuePart}`;
}

async function publishOverlayCards(cards: VlmCardResult[], immediate = false): Promise<void> {
  try {
    const res = await fetch("/api/overlay/publish", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cards, immediate }),
    });
    if (res.ok) {
      renderObsStatus((await res.json()) as OverlayControlSnapshot);
    }
  } catch {
    // Ignore transient network errors
  }
}

async function resetOverlayHand(immediate = false): Promise<void> {
  try {
    const res = await fetch("/api/overlay/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ immediate }),
    });
    if (res.ok) {
      renderObsStatus((await res.json()) as OverlayControlSnapshot);
    }
  } catch {
    // Ignore transient network errors
  }
}

async function syncOverlayConfigToServer(): Promise<void> {
  try {
    const res = await fetch("/api/overlay/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings.obsConfig),
    });
    if (res.ok) {
      renderObsStatus((await res.json()) as OverlayControlSnapshot);
    }
  } catch {
    // Ignore transient network errors
  }
}

function usingCardGate(): boolean {
  return settings.autoSettle && settings.cardGate && cvRecognizer !== null;
}

function updateMotionUi(step: MotionStepResult): void {
  const pct = Math.min(100, Math.round((step.mad / 18) * 100));
  motionMeterBar.style.width = `${pct}%`;
  motionMeterBar.style.backgroundColor =
    usingCardGate() && lastGateStep.state === "bursting"
      ? "var(--amber)"
      : step.state === "moving"
        ? "var(--amber)"
        : step.state === "settling"
          ? "var(--blue)"
          : "var(--accent)";
  motionMadText.textContent = `MAD ${step.mad.toFixed(1)}`;

  if (usingCardGate()) {
    const corners = lastGateStep.signal.acceptedCount + lastGateStep.signal.shapeCount;
    if (lastGateStep.state === "bursting") {
      motionReadout.textContent = `Gate: Corner Seen (${corners})`;
      if (!isIdentifying) setBadge("Card Lift Seen...", "moving");
    } else if (lastGateStep.state === "cooldown") {
      motionReadout.textContent = `Gate: Cooldown`;
    } else {
      motionReadout.textContent = `Gate: Watching`;
    }
    return;
  }

  if (step.state === "moving") {
    motionReadout.textContent = `Motion: Moving`;
    if (!isIdentifying) setBadge("Peeling...", "moving");
  } else if (step.state === "settling") {
    motionReadout.textContent = `Motion: Settling ${step.stillFrames}/${step.settleTarget}`;
    if (!isIdentifying) setBadge(`Settling ${step.stillFrames}/${step.settleTarget}`, "moving");
  } else if (step.state === "settled") {
    motionReadout.textContent = `Motion: Settled`;
  } else {
    motionReadout.textContent = `Motion: Idle`;
  }
}

function renderStageCanvas(): void {
  if (!lastFrameRgba) return;
  const { width, height, data } = lastFrameRgba;
  if (mainCanvas.width !== width || mainCanvas.height !== height) {
    mainCanvas.width = width;
    mainCanvas.height = height;
  }

  const imgData = ctx.createImageData(width, height);
  imgData.data.set(data);
  ctx.putImageData(imgData, 0, 0);

  // Draw Peel Zone overlay
  if (settings.roiNorm !== null) {
    const [rx0, ry0, rx1, ry1] = settings.roiNorm;
    const x = rx0 * width;
    const y = ry0 * height;
    const w = (rx1 - rx0) * width;
    const h = (ry1 - ry0) * height;
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
    ctx.font = "bold 12px system-ui, sans-serif";
    ctx.fillText("PEEL ZONE", x + 6, Math.max(16, y - 6));
    ctx.restore();
  }

  // Draw in-progress ROI drag box
  if (dragStart && dragCurrent) {
    const x = Math.min(dragStart.x, dragCurrent.x);
    const y = Math.min(dragStart.y, dragCurrent.y);
    const w = Math.abs(dragCurrent.x - dragStart.x);
    const h = Math.abs(dragCurrent.y - dragStart.y);
    ctx.save();
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }

  // Draw AI card boxes if provided and not mid-request
  const roi = lastCardRoi ?? computeRoiRect(width, height, settings.roiNorm);
  if (!isIdentifying) {
    for (const card of lastCards) {
      if (!card.boxNorm) continue;
      const [bx0, by0, bx1, by1] = card.boxNorm;
      const x = roi.x + bx0 * roi.w;
      const y = roi.y + by0 * roi.h;
      const w = (bx1 - bx0) * roi.w;
      const h = (by1 - by0) * roi.h;
      const sym = SUIT_UNICODE[card.suit];
      const label = `${card.rank}${sym} ${Math.round(card.confidence * 100)}%`;

      ctx.save();
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      ctx.font = "bold 15px system-ui, sans-serif";
      const textW = ctx.measureText(label).width + 12;
      const ty = Math.max(22, y - 4);
      ctx.fillStyle = "rgba(0, 0, 0, 0.8)";
      ctx.fillRect(x, ty - 18, textW, 22);
      ctx.fillStyle = "#4ade80";
      ctx.fillText(label, x + 6, ty - 2);
      ctx.restore();
    }
  }

  // Top-left live HUD pill
  const gateActive = usingCardGate();
  const hudText = isIdentifying
    ? "AI: Reading cards..."
    : gateActive && lastGateStep.state === "bursting"
      ? "CARD LIFT SEEN · CAPTURING PEAK..."
      : lastCards.length > 0
        ? `AI: ${lastCards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join("  ")}`
        : gateActive
          ? settings.roiNorm
            ? "WATCHING PEEL ZONE FOR CARD LIFT"
            : "WATCHING FOR CARD LIFT (TIP: SET PEEL ZONE)"
          : lastMotionStep.state === "moving"
            ? "PEEL MOTION DETECTED"
            : lastMotionStep.state === "settling"
              ? `SETTLING (${lastMotionStep.stillFrames}/${lastMotionStep.settleTarget})...`
              : "AI READY (SET PEEL ZONE OR CLICK IDENTIFY)";

  ctx.save();
  ctx.font = "bold 13px system-ui, sans-serif";
  const hudW = ctx.measureText(hudText).width + 18;
  ctx.fillStyle = "rgba(12, 16, 23, 0.82)";
  ctx.fillRect(12, 12, hudW, 26);
  ctx.fillStyle = isIdentifying
    ? "#60a5fa"
    : gateActive && lastGateStep.state === "bursting"
      ? "#fbbf24"
      : lastCards.length > 0
        ? "#4ade80"
        : !gateActive && (lastMotionStep.state === "moving" || lastMotionStep.state === "settling")
          ? "#fbbf24"
          : "#cbd5e1";
  ctx.fillText(hudText, 21, 30);
  ctx.restore();
}

function captureCropBase64(frameOverride?: {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}): { base64: string; roi: Box } | null {
  const srcFrame = frameOverride ?? lastFrameRgba;
  if (!srcFrame) return null;
  const { width, height, data } = srcFrame;
  const roi = computeRoiRect(width, height, settings.roiNorm);

  // Put full frame on workCanvas (if static image) then crop cleanly to roi
  if (workCanvas.width !== width || workCanvas.height !== height) {
    workCanvas.width = width;
    workCanvas.height = height;
  }
  const imgData = workCtx.createImageData(width, height);
  imgData.data.set(data);
  workCtx.putImageData(imgData, 0, 0);

  // Keep local Ollama crops compact for fast CPU/iGPU patch encoding while keeping cloud crops high-res
  const maxDim = settings.provider === "ollama" ? 640 : 1280;
  const scale = Math.min(1, maxDim / Math.max(roi.w, roi.h));
  const outW = Math.max(1, Math.round(roi.w * scale));
  const outH = Math.max(1, Math.round(roi.h * scale));

  cropCanvas.width = outW;
  cropCanvas.height = outH;
  cropCtx.drawImage(workCanvas, roi.x, roi.y, roi.w, roi.h, 0, 0, outW, outH);

  // Update side-panel preview of exact image sent to AI
  cropPreviewCanvas.width = outW;
  cropPreviewCanvas.height = outH;
  cropPreviewCtx.drawImage(cropCanvas, 0, 0);
  cropEmptyHint.classList.add("hidden");
  cropDimsLabel.textContent = `${outW}×${outH}px`;

  const dataUrl = cropCanvas.toDataURL("image/jpeg", 0.92);
  return { base64: dataUrl, roi };
}

async function identifyCurrentFrame(
  triggerReason: string,
  frameOverride?: { width: number; height: number; data: Uint8ClampedArray }
): Promise<void> {
  if (isIdentifying || (!frameOverride && !lastFrameRgba)) return;
  const captured = captureCropBase64(frameOverride);
  if (!captured) return;

  const epochAtStart = handEpoch;
  const prevConfirmedCards = lastCards;
  const controller = new AbortController();
  activeAbortController = controller;
  isIdentifying = true;
  identifyNowBtn.disabled = true;
  if (triggerReason !== "peel settled" || prevConfirmedCards.length === 0) {
    lastCards = [];
    lastCardRoi = null;
    renderIdentifiedCards([]);
  }
  setBadge("AI Reading...", "reading");
  aiStatusMsg.textContent = `Sending crop (${triggerReason}) to ${settings.provider}...`;
  renderStageCanvas();

  try {
    const res = await fetch("/api/vlm/identify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        imageBase64: captured.base64,
        provider: settings.provider,
        model: vlmModelEl.value.trim() || undefined,
        baseUrl: vlmBaseUrlEl.value.trim() || undefined,
        apiKey: vlmApiKeyEl.value.trim() || undefined,
        maxCards: 2,
      }),
    });

    const json = (await res.json()) as VlmIdentifyResponse | { error?: string };
    if (epochAtStart !== handEpoch) return;

    if (!res.ok || !("ok" in json)) {
      const errMsg = "error" in json && json.error ? json.error : `HTTP ${res.status}`;
      throw new Error(errMsg);
    }

    aiMsReadout.textContent = `AI: ${json.durationMs.toFixed(0)} ms`;

    if (json.cards.length > 0) {
      lastCards = json.cards;
      lastCardRoi = captured.roi;
      renderIdentifiedCards(json.cards);
      if (settings.autoSendObs) {
        void publishOverlayCards(json.cards);
      }
      setBadge(`${json.cards.length} Card${json.cards.length > 1 ? "s" : ""}`, "confirmed");
      aiStatusMsg.textContent = json.notes
        ? `${json.provider}/${json.model} · ${json.notes}`
        : `Confirmed via ${json.provider}/${json.model} (${triggerReason}).`;
    } else if (triggerReason === "peel settled" && prevConfirmedCards.length > 0) {
      // Player laid cards back down face-down after peeking: preserve confirmed hand and OBS overlay.
      lastCards = prevConfirmedCards;
      lastCardRoi = null;
      renderIdentifiedCards(prevConfirmedCards);
      setBadge(`${prevConfirmedCards.length} Card${prevConfirmedCards.length > 1 ? "s" : ""}`, "confirmed");
      aiStatusMsg.textContent = "Card backs/table after peel · Keeping confirmed hand (click Reset Hand for next).";
    } else {
      lastCards = [];
      lastCardRoi = null;
      renderIdentifiedCards([]);
      if (settings.autoSendObs) {
        void resetOverlayHand(false);
      }
      setBadge("No Cards", "idle");
      aiStatusMsg.textContent = json.notes
        ? `No cards detected · ${json.notes}`
        : "No readable cards detected in Peel Zone.";
    }
    renderStageCanvas();
  } catch (err) {
    if (epochAtStart !== handEpoch || (err instanceof DOMException && err.name === "AbortError")) {
      return;
    }
    const msg = err instanceof Error ? err.message : String(err);
    setBadge("AI Error", "error");
    aiStatusMsg.textContent = `Error: ${msg}`;
    vlmConfigHint.textContent = msg;
    vlmConfigHint.className = "cal-status error";
  } finally {
    if (activeAbortController === controller) {
      activeAbortController = null;
      isIdentifying = false;
      identifyNowBtn.disabled = !lastFrameRgba;
    }
  }
}

function isDuplicateVideoFrame(
  prev: { width: number; height: number; data: Uint8ClampedArray } | null,
  curr: { width: number; height: number; data: Uint8ClampedArray }
): boolean {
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

function evaluateCardGateOnFrame(
  frame: { width: number; height: number; data: Uint8ClampedArray },
  mad: number,
  nowMs: number
): CardGateStepResult {
  if (!cvRecognizer) {
    return lastGateStep;
  }
  const roi = computeRoiRect(frame.width, frame.height, settings.roiNorm);
  const scale = Math.min(1, 560 / Math.max(roi.w, roi.h));
  const outW = Math.max(32, Math.round(roi.w * scale));
  const outH = Math.max(32, Math.round(roi.h * scale));

  if (cvCanvas.width !== outW || cvCanvas.height !== outH) {
    cvCanvas.width = outW;
    cvCanvas.height = outH;
  }
  cvCtx.drawImage(workCanvas, roi.x, roi.y, roi.w, roi.h, 0, 0, outW, outH);
  const imgData = cvCtx.getImageData(0, 0, outW, outH);
  const res = analyzeFrame({ width: outW, height: outH, data: imgData.data }, cvCfg, cvRecognizer);
  const signal = evaluateCvPredictions(res.predictions, mad, outW, outH);
  return cardGate.update(signal, nowMs, !isIdentifying);
}

function liveLoop(): void {
  if (activeStream && !isFrozen && videoEl.readyState >= 2) {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (vw > 0 && vh > 0) {
      if (workCanvas.width !== vw || workCanvas.height !== vh) {
        workCanvas.width = vw;
        workCanvas.height = vh;
      }
      workCtx.drawImage(videoEl, 0, 0, vw, vh);
      const frame = workCtx.getImageData(0, 0, vw, vh);
      lastFrameRgba = { width: vw, height: vh, data: frame.data };
      identifyNowBtn.disabled = isIdentifying;

      const now = performance.now();
      const dt = now - lastFrameTime;
      lastFrameTime = now;
      if (dt > 0) {
        const inst = 1000 / dt;
        smoothedFps = smoothedFps > 0 ? smoothedFps * 0.85 + inst * 0.15 : inst;
        fpsReadout.textContent = `FPS: ${smoothedFps.toFixed(1)}`;
      }

      // Skip 60Hz rAF duplicates of the same buffered webcam frame so MAD=0 doesn't wipe motionFrames.
      const isDup = isDuplicateVideoFrame(prevMotionFrame, lastFrameRgba);
      const gateMode = usingCardGate();
      if (!isDup || now - lastMotionEvalMs >= 120) {
        lastMotionEvalMs = now;
        if (!isDup) {
          prevMotionFrame = {
            width: lastFrameRgba.width,
            height: lastFrameRgba.height,
            data: new Uint8ClampedArray(lastFrameRgba.data),
          };
        }

        lastMotionStep = motionDetector.update(
          lastFrameRgba,
          settings.roiNorm,
          now,
          !isIdentifying && !gateMode
        );
        if (!gateMode) {
          if (lastMotionStep.state === "moving" || lastMotionStep.state === "idle") {
            bestSettleFrame = null;
            bestSettleMad = Infinity;
          } else if (
            (lastMotionStep.state === "settling" || lastMotionStep.shouldTrigger) &&
            lastMotionStep.mad <= bestSettleMad
          ) {
            bestSettleMad = lastMotionStep.mad;
            bestSettleFrame = {
              width: lastFrameRgba.width,
              height: lastFrameRgba.height,
              data: new Uint8ClampedArray(lastFrameRgba.data),
            };
          }
        }

        updateMotionUi(lastMotionStep);
      }

      if (gateMode && now - lastCvEvalMs >= 140) {
        lastCvEvalMs = now;
        lastGateStep = evaluateCardGateOnFrame(lastFrameRgba, lastMotionStep.mad, now);
        if (lastGateStep.resetBest) {
          bestSettleFrame = null;
          bestSettleMad = Infinity;
        } else if (lastGateStep.captureBest) {
          bestSettleFrame = {
            width: lastFrameRgba.width,
            height: lastFrameRgba.height,
            data: new Uint8ClampedArray(lastFrameRgba.data),
          };
        }
        updateMotionUi(lastMotionStep);
      }

      renderStageCanvas();

      if (gateMode && lastGateStep.shouldTrigger && !isIdentifying) {
        const peak = bestSettleFrame ?? lastFrameRgba;
        lastGateStep = { ...lastGateStep, shouldTrigger: false };
        bestSettleFrame = null;
        bestSettleMad = Infinity;
        void identifyCurrentFrame("peel settled", peak);
      } else if (!gateMode && settings.autoSettle && lastMotionStep.shouldTrigger && !isIdentifying) {
        const sharpest = bestSettleFrame ?? lastFrameRgba;
        lastMotionStep = { ...lastMotionStep, shouldTrigger: false };
        bestSettleFrame = null;
        bestSettleMad = Infinity;
        void identifyCurrentFrame("peel settled", sharpest);
      }
    }
  }
  rafId = requestAnimationFrame(liveLoop);
}

async function populateCameras(): Promise<void> {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const videos = devices.filter((d) => d.kind === "videoinput");
  const activeDeviceId = activeStream?.getVideoTracks()[0]?.getSettings().deviceId ?? "";
  const prev = activeDeviceId || cameraSelect.value;

  const labelCounts = new Map<string, number>();
  for (const dev of videos) {
    if (dev.label) {
      labelCounts.set(dev.label, (labelCounts.get(dev.label) ?? 0) + 1);
    }
  }
  const seenLabels = new Map<string, number>();

  cameraSelect.innerHTML = "";
  if (videos.length === 1 && !videos[0].label && !videos[0].deviceId) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Click Start Camera to Allow & List Cameras";
    cameraSelect.appendChild(opt);
    return;
  }

  videos.forEach((dev, idx) => {
    const opt = document.createElement("option");
    opt.value = dev.deviceId;
    if (!dev.label) {
      opt.textContent = `Camera #${idx + 1}`;
    } else if ((labelCounts.get(dev.label) ?? 0) > 1) {
      const n = (seenLabels.get(dev.label) ?? 0) + 1;
      seenLabels.set(dev.label, n);
      opt.textContent = `${dev.label} (#${n})`;
    } else {
      opt.textContent = dev.label;
    }
    cameraSelect.appendChild(opt);
  });
  if (prev && videos.some((v) => v.deviceId === prev)) {
    cameraSelect.value = prev;
  }
}

async function startCamera(): Promise<void> {
  stopCamera();
  const deviceId = cameraSelect.value;
  const constraints: MediaStreamConstraints = {
    video: deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
      : { width: { ideal: 1280 }, height: { ideal: 720 } },
    audio: false,
  };

  activeStream = await navigator.mediaDevices.getUserMedia(constraints);
  videoEl.srcObject = activeStream;
  await videoEl.play();
  await populateCameras();

  isFrozen = false;
  freezeBtn.disabled = false;
  freezeBtn.textContent = "Freeze Frame";
  toggleCameraBtn.textContent = "Stop Camera";
  emptyHint.classList.add("hidden");
  bestSettleFrame = null;
  bestSettleMad = Infinity;
  prevMotionFrame = null;
  lastMotionEvalMs = -Infinity;
  lastCvEvalMs = -Infinity;
  motionDetector.reset();
  cardGate.reset();
  if (rafId === null) rafId = requestAnimationFrame(liveLoop);
}

function stopCamera(): void {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  if (activeStream) {
    activeStream.getTracks().forEach((t) => t.stop());
    activeStream = null;
  }
  videoEl.srcObject = null;
  bestSettleFrame = null;
  bestSettleMad = Infinity;
  prevMotionFrame = null;
  lastMotionEvalMs = -Infinity;
  lastCvEvalMs = -Infinity;
  cardGate.reset();
  toggleCameraBtn.textContent = "Start Camera";
  freezeBtn.disabled = true;
}

function resetHandState(syncObs = true): void {
  handEpoch++;
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  isIdentifying = false;
  identifyNowBtn.disabled = !lastFrameRgba;
  lastCards = [];
  lastCardRoi = null;
  bestSettleFrame = null;
  bestSettleMad = Infinity;
  prevMotionFrame = null;
  lastMotionEvalMs = -Infinity;
  lastCvEvalMs = -Infinity;
  motionDetector.reset();
  cardGate.reset();
  renderIdentifiedCards([]);
  setBadge("Idle", "idle");
  aiStatusMsg.textContent = "Hand reset. Waiting for next card peel...";
  renderStageCanvas();
  if (syncObs && settings.autoSendObs) {
    void resetOverlayHand(false);
  }
}

function canvasCoords(ev: MouseEvent): { x: number; y: number } {
  const rect = mainCanvas.getBoundingClientRect();
  return {
    x: (ev.clientX - rect.left) * (mainCanvas.width / rect.width),
    y: (ev.clientY - rect.top) * (mainCanvas.height / rect.height),
  };
}

// Event listeners
toggleCameraBtn.addEventListener("click", async () => {
  if (activeStream) {
    stopCamera();
  } else {
    try {
      await startCamera();
    } catch (err) {
      alert(`Could not open webcam: ${err instanceof Error ? err.message : String(err)}`);
    }
  }
});

cameraSelect.addEventListener("change", async () => {
  if (!activeStream) return;
  try {
    await startCamera();
  } catch (err) {
    alert(`Could not switch webcam: ${err instanceof Error ? err.message : String(err)}`);
  }
});

identifyNowBtn.addEventListener("click", () => {
  void identifyCurrentFrame("manual");
});

freezeBtn.addEventListener("click", () => {
  isFrozen = !isFrozen;
  freezeBtn.textContent = isFrozen ? "Resume Live" : "Freeze Frame";
});

resetHandBtn.addEventListener("click", () => {
  resetHandState();
});

autoSettleEl.addEventListener("change", () => {
  settings.autoSettle = autoSettleEl.checked;
  saveSettings();
});

cardGateEl.addEventListener("change", () => {
  settings.cardGate = cardGateEl.checked;
  bestSettleFrame = null;
  bestSettleMad = Infinity;
  cardGate.reset();
  motionDetector.reset();
  saveSettings();
});

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  stopCamera();
  emptyHint.classList.add("hidden");

  const img = new Image();
  img.onload = () => {
    workCanvas.width = img.width;
    workCanvas.height = img.height;
    workCtx.drawImage(img, 0, 0);
    const frame = workCtx.getImageData(0, 0, img.width, img.height);
    lastFrameRgba = { width: img.width, height: img.height, data: frame.data };
    identifyNowBtn.disabled = false;
    resetHandState(false);
    URL.revokeObjectURL(img.src);
    void identifyCurrentFrame("test image");
  };
  img.src = URL.createObjectURL(file);
});

drawRoiBtn.addEventListener("click", () => {
  isDrawingRoiMode = !isDrawingRoiMode;
  drawRoiBtn.classList.toggle("active-mode", isDrawingRoiMode);
  drawRoiBtn.textContent = isDrawingRoiMode ? "Drag on Video..." : "Set Peel Zone";
});

clearRoiBtn.addEventListener("click", () => {
  settings.roiNorm = null;
  clearRoiBtn.hidden = true;
  saveSettings();
  resetHandState();
});

mainCanvas.addEventListener("mousedown", (ev) => {
  if (!isDrawingRoiMode) return;
  dragStart = canvasCoords(ev);
  dragCurrent = dragStart;
});

mainCanvas.addEventListener("mousemove", (ev) => {
  if (!isDrawingRoiMode || !dragStart) return;
  dragCurrent = canvasCoords(ev);
  if (!activeStream || isFrozen) renderStageCanvas();
});

mainCanvas.addEventListener("mouseup", (ev) => {
  if (!isDrawingRoiMode || !dragStart) return;
  const end = canvasCoords(ev);
  const x0 = Math.max(0, Math.min(dragStart.x, end.x)) / mainCanvas.width;
  const y0 = Math.max(0, Math.min(dragStart.y, end.y)) / mainCanvas.height;
  const x1 = Math.min(1, Math.max(dragStart.x, end.x)) / mainCanvas.width;
  const y1 = Math.min(1, Math.max(dragStart.y, end.y)) / mainCanvas.height;

  dragStart = null;
  dragCurrent = null;
  isDrawingRoiMode = false;
  drawRoiBtn.classList.remove("active-mode");
  drawRoiBtn.textContent = "Set Peel Zone";

  if (x1 - x0 > 0.05 && y1 - y0 > 0.05) {
    settings.roiNorm = [x0, y0, x1, y1];
    clearRoiBtn.hidden = false;
    saveSettings();
    resetHandState();
  } else if (!activeStream || isFrozen) {
    renderStageCanvas();
  }
});

vlmProviderEl.addEventListener("change", () => {
  settings.provider = vlmProviderEl.value as VlmProvider;
  saveSettings();
  syncProviderInputs();
});

vlmModelEl.addEventListener("input", () => {
  const val = vlmModelEl.value.trim();
  if (val) {
    settings.models[settings.provider] = val;
  } else {
    delete settings.models[settings.provider];
  }
  saveSettings();
  const effectiveModel = val || serverConfig?.providers[settings.provider]?.defaultModel || "default";
  providerReadout.textContent = `Provider: ${settings.provider} (${effectiveModel})`;
});

vlmBaseUrlEl.addEventListener("input", () => {
  const val = vlmBaseUrlEl.value.trim();
  if (val) {
    settings.baseUrls[settings.provider] = val;
  } else {
    delete settings.baseUrls[settings.provider];
  }
  saveSettings();
  syncProviderInputs();
});

vlmApiKeyEl.addEventListener("input", () => {
  if (settings.rememberKey) {
    settings.apiKeys = settings.apiKeys ?? {};
    settings.apiKeys[settings.provider] = vlmApiKeyEl.value;
    saveSettings();
  }
  syncProviderInputs();
});

rememberKeyEl.addEventListener("change", () => {
  settings.rememberKey = rememberKeyEl.checked;
  if (settings.rememberKey) {
    settings.apiKeys = settings.apiKeys ?? {};
    settings.apiKeys[settings.provider] = vlmApiKeyEl.value;
  } else {
    settings.apiKeys = {};
  }
  saveSettings();
});

motionSensitivityEl.addEventListener("change", () => {
  settings.sensitivity = motionSensitivityEl.value as "sensitive" | "balanced" | "strict";
  applyMotionSensitivity(settings.sensitivity);
  motionDetector.reset();
  saveSettings();
});

autoSendObsEl.addEventListener("change", () => {
  settings.autoSendObs = autoSendObsEl.checked;
  saveSettings();
});

sendObsBtn.addEventListener("click", () => {
  if (lastCards.length > 0) {
    void publishOverlayCards(lastCards);
  }
});

clearObsBtn.addEventListener("click", () => {
  void resetOverlayHand(true);
});

copyObsUrlBtn.addEventListener("click", async () => {
  const url = `${window.location.origin}/overlay`;
  try {
    await navigator.clipboard.writeText(url);
    obsCopyHint.textContent = `Copied: ${url}`;
    obsCopyHint.className = "cal-status";
  } catch {
    obsCopyHint.textContent = `OBS URL: ${url}`;
    obsCopyHint.className = "cal-status";
  }
});

function readObsConfigFromInputs(): void {
  settings.obsConfig = {
    playerName: obsPlayerNameEl.value.trim(),
    delaySec: Math.max(0, Math.min(600, Number(obsDelaySecEl.value) || 0)),
    position: obsPositionEl.value as OverlayPosition,
    scale: Number(obsScaleEl.value) || 1,
    fourColor: obsFourColorEl.checked,
    showFoldedBacks: obsShowBacksEl.checked,
  };
  saveSettings();
  void syncOverlayConfigToServer();
}

obsPlayerNameEl.addEventListener("input", readObsConfigFromInputs);
obsDelaySecEl.addEventListener("change", readObsConfigFromInputs);
obsPositionEl.addEventListener("change", readObsConfigFromInputs);
obsScaleEl.addEventListener("change", readObsConfigFromInputs);
obsFourColorEl.addEventListener("change", readObsConfigFromInputs);
obsShowBacksEl.addEventListener("change", readObsConfigFromInputs);

// Boot
void (async () => {
  autoSettleEl.checked = settings.autoSettle;
  cardGateEl.checked = settings.cardGate;
  autoSendObsEl.checked = settings.autoSendObs;
  obsPlayerNameEl.value = settings.obsConfig.playerName;
  obsDelaySecEl.value = String(settings.obsConfig.delaySec);
  obsPositionEl.value = settings.obsConfig.position;
  obsScaleEl.value = String(settings.obsConfig.scale);
  obsFourColorEl.checked = settings.obsConfig.fourColor;
  obsShowBacksEl.checked = settings.obsConfig.showFoldedBacks;

  motionSensitivityEl.value = settings.sensitivity;
  rememberKeyEl.checked = settings.rememberKey;
  clearRoiBtn.hidden = settings.roiNorm === null;
  applyMotionSensitivity(settings.sensitivity);

  try {
    const [cfgRes, tplRes] = await Promise.all([fetch("/api/vlm/config"), fetch("/api/templates")]);
    if (cfgRes.ok) {
      serverConfig = (await cfgRes.json()) as VlmConfigSummary;
      if (!localStorage.getItem(STORAGE_KEY)) {
        settings.provider = serverConfig.defaultProvider;
      }
    }
    if (tplRes.ok) {
      const payload = (await tplRes.json()) as TemplatePayload;
      const lib = new TemplateLibrary(cvCfg.recognizer, payload);
      cvRecognizer = new CardRecognizer(cvCfg.recognizer, lib, cvCfg.detector);
    }
  } catch {
    // Ignore offline config/template fetch failure during initial boot
  }

  await syncOverlayConfigToServer();
  const obsEs = new EventSource("/api/overlay/stream?role=control");
  obsEs.addEventListener("state", (ev) => {
    try {
      renderObsStatus(JSON.parse((ev as MessageEvent<string>).data) as OverlayControlSnapshot);
    } catch {
      // Ignore malformed SSE payload
    }
  });

  syncProviderInputs();
  navigator.mediaDevices?.addEventListener?.("devicechange", () => {
    void populateCameras();
  });
  await populateCameras();
})();
