import { SUIT_UNICODE, createDefaultConfig } from "../cv/config.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import type { TemplatePayload } from "../cv/types.js";
import {
  createDefaultOverlayConfig,
  type OverlayConfig,
  type OverlayControlSnapshot,
  type OverlayPosition,
} from "../vlm/overlayTypes.js";
import type { VlmCardResult, VlmConfigSummary, VlmProvider } from "../vlm/types.js";
import {
  BrowserCameraSession,
  type CameraTileElements,
  type CapturedPreviewInfo,
  type MotionSensitivity,
} from "./cameraSession.js";
import {
  dispatchRecognitionRequest,
  testBrowserLlmConnection,
  validateByokKeyFormat,
  type KeyStorageMode,
} from "./directRecognition.js";
import { isLocalEndpoint } from "../vlm/clientCore.js";

const STORAGE_KEY = "poker-stream:webapp-settings:v2";
const SESSION_BYOK_KEY = "poker-stream:byok:session:v1";
const LOCAL_BYOK_KEY = "poker-stream:byok:local:v1";

interface CameraPref {
  enabled: boolean;
  playerName: string;
  roiNorm: [number, number, number, number] | null;
  shadowBoost?: number;
  hwBrightness?: number;
}

interface SavedSettings {
  tableId: string;
  provider: VlmProvider;
  models: Partial<Record<VlmProvider, string>>;
  baseUrls: Partial<Record<VlmProvider, string>>;
  autoSettle: boolean;
  cardGate: boolean;
  autoSendObs: boolean;
  obsConfig: OverlayConfig;
  sensitivity: MotionSensitivity;
  keyStorageMode: KeyStorageMode;
  cameras: Record<string, CameraPref>;
}

const inMemoryApiKeys: Partial<Record<VlmProvider, string>> = {};
const verifiedKeySignatures = new Map<string, "ok" | "err">();

interface DiscoveredCamera {
  deviceId: string;
  label: string;
}

function makeRoomId(): string {
  const bytes = new Uint8Array(4);
  if (window.crypto?.getRandomValues) {
    window.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 4; i++) bytes[i] = Math.floor(Math.random() * 256);
  }
  return `tbl_${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
}

function isValidProvider(val: unknown): val is VlmProvider {
  return (
    val === "openai" ||
    val === "anthropic" ||
    val === "gemini" ||
    val === "custom" ||
    val === "ollama"
  );
}

function loadByokKeysIntoMemory(mode: KeyStorageMode): void {
  for (const k of Object.keys(inMemoryApiKeys) as VlmProvider[]) {
    delete inMemoryApiKeys[k];
  }
  try {
    if (mode === "memory") {
      sessionStorage.removeItem(SESSION_BYOK_KEY);
      localStorage.removeItem(LOCAL_BYOK_KEY);
      return;
    }
    const raw =
      mode === "session"
        ? sessionStorage.getItem(SESSION_BYOK_KEY)
        : localStorage.getItem(LOCAL_BYOK_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    for (const [k, v] of Object.entries(parsed)) {
      if (isValidProvider(k) && typeof v === "string" && v.trim()) {
        inMemoryApiKeys[k] = v;
      }
    }
  } catch {
    // Ignore corrupt or restricted web storage
  }
}

function persistByokKeys(): void {
  try {
    if (settings.keyStorageMode === "memory") {
      sessionStorage.removeItem(SESSION_BYOK_KEY);
      localStorage.removeItem(LOCAL_BYOK_KEY);
      return;
    }
    const cleanPayload: Partial<Record<VlmProvider, string>> = {};
    for (const [k, v] of Object.entries(inMemoryApiKeys)) {
      if (isValidProvider(k) && typeof v === "string" && v.trim()) {
        cleanPayload[k] = v.trim();
      }
    }
    if (settings.keyStorageMode === "session") {
      sessionStorage.setItem(SESSION_BYOK_KEY, JSON.stringify(cleanPayload));
      localStorage.removeItem(LOCAL_BYOK_KEY);
    } else {
      localStorage.setItem(LOCAL_BYOK_KEY, JSON.stringify(cleanPayload));
      sessionStorage.removeItem(SESSION_BYOK_KEY);
    }
  } catch {
    // Ignore storage quota errors
  }
}

function loadSettings(): SavedSettings {
  const defaultObs = createDefaultOverlayConfig();
  const urlTable = new URLSearchParams(window.location.search).get("table")?.trim();
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<SavedSettings> & { apiKeys?: unknown };
      const keyStorageMode: KeyStorageMode =
        parsed.keyStorageMode === "session" || parsed.keyStorageMode === "local"
          ? parsed.keyStorageMode
          : "memory";

      const loaded: SavedSettings = {
        tableId: urlTable || parsed.tableId || makeRoomId(),
        provider: isValidProvider(parsed.provider) ? parsed.provider : "openai",
        models: parsed.models ?? {},
        baseUrls: parsed.baseUrls ?? {},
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
        keyStorageMode,
        cameras: parsed.cameras ?? {},
      };
      // Purge any legacy plaintext apiKeys field from persistent webapp-settings storage
      if ("apiKeys" in parsed || "rememberKey" in parsed || "routeMode" in parsed) {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(loaded));
        } catch {
          // Ignore
        }
      }
      loadByokKeysIntoMemory(keyStorageMode);
      return loaded;
    }
  } catch {
    // Ignore corrupt localStorage
  }
  loadByokKeysIntoMemory("memory");
  return {
    tableId: urlTable || makeRoomId(),
    provider: "openai",
    models: {},
    baseUrls: {},
    autoSettle: true,
    cardGate: true,
    autoSendObs: true,
    obsConfig: defaultObs,
    sensitivity: "balanced",
    keyStorageMode: "memory",
    cameras: {},
  };
}

let settings: SavedSettings = loadSettings();

function saveSettings(): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota errors
  }
}

// DOM refs
const camerasCountReadout = document.getElementById("camerasCountReadout") as HTMLSpanElement;
const aiMsReadout = document.getElementById("aiMsReadout") as HTMLSpanElement;
const providerReadout = document.getElementById("providerReadout") as HTMLSpanElement;
const authUserPill = document.getElementById("authUserPill") as HTMLDivElement;
const authAvatarImg = document.getElementById("authAvatarImg") as HTMLImageElement;
const authUserName = document.getElementById("authUserName") as HTMLSpanElement;
const logoutBtn = document.getElementById("logoutBtn") as HTMLButtonElement;

const allowCamerasBtn = document.getElementById("allowCamerasBtn") as HTMLButtonElement;
const enableAllCamsBtn = document.getElementById("enableAllCamsBtn") as HTMLButtonElement;
const disableAllCamsBtn = document.getElementById("disableAllCamsBtn") as HTMLButtonElement;
const imageInput = document.getElementById("imageInput") as HTMLInputElement;
const resetAllBtn = document.getElementById("resetAllBtn") as HTMLButtonElement;
const autoSettleEl = document.getElementById("autoSettleEl") as HTMLInputElement;
const cardGateEl = document.getElementById("cardGateEl") as HTMLInputElement;

const permStatusBadge = document.getElementById("permStatusBadge") as HTMLSpanElement;
const permStatusHint = document.getElementById("permStatusHint") as HTMLParagraphElement;
const cameraDevicesList = document.getElementById("cameraDevicesList") as HTMLDivElement;
const camerasGrid = document.getElementById("camerasGrid") as HTMLDivElement;
const emptyGridHint = document.getElementById("emptyGridHint") as HTMLDivElement;

const tableIdInput = document.getElementById("tableIdInput") as HTMLInputElement;
const newTableBtn = document.getElementById("newTableBtn") as HTMLButtonElement;
const obsViewersBadge = document.getElementById("obsViewersBadge") as HTMLSpanElement;
const obsBroadcastStatus = document.getElementById("obsBroadcastStatus") as HTMLParagraphElement;
const autoSendObsEl = document.getElementById("autoSendObsEl") as HTMLInputElement;
const clearObsBtn = document.getElementById("clearObsBtn") as HTMLButtonElement;
const copyObsUrlBtn = document.getElementById("copyObsUrlBtn") as HTMLButtonElement;
const openObsPreviewLink = document.getElementById("openObsPreviewLink") as HTMLAnchorElement;
const obsDelaySecEl = document.getElementById("obsDelaySec") as HTMLInputElement;
const obsScaleEl = document.getElementById("obsScale") as HTMLSelectElement;
const obsPositionEl = document.getElementById("obsPosition") as HTMLSelectElement;
const obsFourColorEl = document.getElementById("obsFourColor") as HTMLInputElement;
const obsShowBacksEl = document.getElementById("obsShowBacks") as HTMLInputElement;
const obsCopyHint = document.getElementById("obsCopyHint") as HTMLDivElement;

const vlmProviderEl = document.getElementById("vlmProvider") as HTMLSelectElement;
const vlmModelEl = document.getElementById("vlmModel") as HTMLInputElement;
const vlmBaseUrlEl = document.getElementById("vlmBaseUrl") as HTMLInputElement;
const vlmApiKeyEl = document.getElementById("vlmApiKey") as HTMLInputElement;
const keyStorageModeEl = document.getElementById("keyStorageMode") as HTMLSelectElement;
const byokStatusBadge = document.getElementById("byokStatusBadge") as HTMLSpanElement;
const motionSensitivityEl = document.getElementById("motionSensitivity") as HTMLSelectElement;
const testAiBtn = document.getElementById("testAiBtn") as HTMLButtonElement;
const clearKeysBtn = document.getElementById("clearKeysBtn") as HTMLButtonElement;
const vlmConfigHint = document.getElementById("vlmConfigHint") as HTMLDivElement;

const captureModal = document.getElementById("captureModal") as HTMLDivElement;
const captureModalBackdrop = document.getElementById("captureModalBackdrop") as HTMLDivElement;
const captureModalClose = document.getElementById("captureModalClose") as HTMLButtonElement;
const captureModalTitle = document.getElementById("captureModalTitle") as HTMLElement;
const captureModalMeta = document.getElementById("captureModalMeta") as HTMLSpanElement;
const captureModalImg = document.getElementById("captureModalImg") as HTMLImageElement;
const captureModalCards = document.getElementById("captureModalCards") as HTMLSpanElement;
const captureModalNotes = document.getElementById("captureModalNotes") as HTMLSpanElement;

let activeModalImageUrl = "";

function renderCaptureModalInfo(info: CapturedPreviewInfo): void {
  captureModalTitle.textContent = `${info.playerName} — Captured Frame`;
  captureModalMeta.textContent = `${info.width}×${info.height} · Trigger: ${info.reason} · ${info.capturedAt}`;
  captureModalImg.src = info.imageDataUrl;
  captureModalCards.textContent = info.cardsText;
  captureModalCards.className =
    info.statusKind === "idle" ? "status-pill" : `status-pill ${info.statusKind}`;
  captureModalNotes.textContent = info.notes;
}

function openCaptureModal(info: CapturedPreviewInfo): void {
  activeModalImageUrl = info.imageDataUrl;
  renderCaptureModalInfo(info);
  captureModal.hidden = false;
  captureModalClose.focus();
}

function closeCaptureModal(): void {
  captureModal.hidden = true;
  activeModalImageUrl = "";
  captureModalImg.removeAttribute("src");
}

captureModalBackdrop.addEventListener("click", closeCaptureModal);
captureModalClose.addEventListener("click", closeCaptureModal);
window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && !captureModal.hidden) {
    closeCaptureModal();
  }
});

const cvCfg = createDefaultConfig();
let cvRecognizer: CardRecognizer | null = null;
let serverConfig: VlmConfigSummary | null = null;
let discoveredCameras: DiscoveredCamera[] = [];
const activeSessions = new Map<string, BrowserCameraSession>();
interface AuthUserInfo {
  id: string;
  provider: string;
  name: string;
  email?: string;
  avatarUrl?: string;
  defaultTableId: string;
}

let obsEs: EventSource | null = null;
let latestOverlaySnap: OverlayControlSnapshot | null = null;
let obsCountdownTimer: number | null = null;
let authEnabled = false;
let currentObsToken = "";
let currentUser: AuthUserInfo | null = null;

function buildOverlayUrl(): string {
  const table = settings.tableId.trim() || "default";
  const sp = new URLSearchParams({ table });
  if (currentObsToken) {
    sp.set("obsToken", currentObsToken);
  }
  return `${window.location.origin}/overlay?${sp.toString()}`;
}

function updateOverlayLinks(): void {
  const url = buildOverlayUrl();
  const parsed = new URL(url);
  openObsPreviewLink.href = `${parsed.pathname}${parsed.search}`;
  if (!obsCopyHint.textContent?.startsWith("Copied:")) {
    obsCopyHint.textContent = `OBS Browser Source: ${url}`;
    obsCopyHint.className = "cal-status";
  }
}

async function refreshObsToken(): Promise<boolean> {
  try {
    const res = await fetch(
      `/api/overlay/token?table=${encodeURIComponent(settings.tableId.trim() || "default")}`
    );
    if (res.status === 401) {
      window.location.href = "/login";
      return false;
    }
    const json = (await res.json()) as { tableId?: string; obsToken?: string; error?: string };
    if (!res.ok) {
      obsCopyHint.textContent = json.error || "Unable to authorize Table ID";
      obsCopyHint.className = "cal-status error";
      return false;
    }
    if (json.tableId) {
      settings.tableId = json.tableId;
      tableIdInput.value = json.tableId;
    }
    currentObsToken = json.obsToken ?? "";
    updateOverlayLinks();
    return true;
  } catch {
    return false;
  }
}

const DEFAULT_PROVIDER_MODELS: Record<VlmProvider, string> = {
  openai: "gpt-4o-mini",
  anthropic: "claude-sonnet-4-20250514",
  gemini: "gemini-2.5-flash",
  custom: "gpt-4o-mini",
  ollama: "qwen2.5vl:3b",
};

const DEFAULT_PROVIDER_URLS: Record<VlmProvider, string> = {
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com",
  gemini: "https://generativelanguage.googleapis.com",
  custom: "https://openrouter.ai/api/v1",
  ollama: "http://127.0.0.1:11434",
};

function getActiveApiKey(provider: VlmProvider = settings.provider): string {
  return (inMemoryApiKeys[provider] ?? "").trim();
}

function getKeySignature(provider: VlmProvider, baseUrl: string, key: string): string {
  return `${provider}::${baseUrl}::${key}`;
}

function getEffectiveModel(): string {
  return (
    vlmModelEl.value.trim() ||
    serverConfig?.providers[settings.provider]?.defaultModel ||
    DEFAULT_PROVIDER_MODELS[settings.provider]
  );
}

function getEffectiveBaseUrl(): string {
  return (
    vlmBaseUrlEl.value.trim() ||
    serverConfig?.providers[settings.provider]?.defaultBaseUrl ||
    DEFAULT_PROVIDER_URLS[settings.provider]
  );
}

function storageModeLabel(mode: KeyStorageMode): string {
  if (mode === "session") return "sessionStorage (cleared when tab closes)";
  if (mode === "local") return "localStorage (persistent on device)";
  return "browser memory (cleared on reload)";
}

function refreshProviderStatusHint(): void {
  const provider = settings.provider;
  const baseUrl = getEffectiveBaseUrl();
  const isLocal = provider === "ollama" || isLocalEndpoint(baseUrl);
  const rawKey = vlmApiKeyEl.value.trim() || getActiveApiKey(provider);
  const storageText = storageModeLabel(settings.keyStorageMode);
  const check = validateByokKeyFormat(provider, baseUrl, rawKey);
  const verifiedState = verifiedKeySignatures.get(getKeySignature(provider, baseUrl, rawKey));

  if (isLocal && !rawKey) {
    vlmApiKeyEl.placeholder =
      provider === "ollama" ? "Not needed for local Ollama" : "Optional for local endpoint";
    if (verifiedState === "ok") {
      byokStatusBadge.textContent = "Local Verified ✓";
      byokStatusBadge.className = "status-pill confirmed";
    } else if (verifiedState === "err") {
      byokStatusBadge.textContent = "Local Offline";
      byokStatusBadge.className = "status-pill error";
    } else {
      byokStatusBadge.textContent = "Local Direct";
      byokStatusBadge.className = "status-pill confirmed";
    }
    vlmConfigHint.textContent =
      provider === "ollama" &&
      window.location.hostname !== "localhost" &&
      window.location.hostname !== "127.0.0.1"
        ? `Direct browser → Ollama on YOUR device (${baseUrl}). Ensure OLLAMA_ORIGINS="*" is set.`
        : `Direct browser → local runtime (${baseUrl}). Backend uninvolved.`;
    vlmConfigHint.className = verifiedState === "err" ? "cal-status error" : "cal-status";
  } else if (!rawKey) {
    vlmApiKeyEl.placeholder = `Paste ${provider} key (${storageText})`;
    byokStatusBadge.textContent = "Key Required";
    byokStatusBadge.className = "status-pill moving";
    vlmConfigHint.textContent = check.reason;
    vlmConfigHint.className = "cal-status error";
  } else if (!check.valid) {
    vlmApiKeyEl.placeholder = `Stored in ${storageText}`;
    byokStatusBadge.textContent = "Invalid Format";
    byokStatusBadge.className = "status-pill error";
    vlmConfigHint.textContent = check.reason;
    vlmConfigHint.className = "cal-status error";
  } else if (verifiedState === "ok") {
    byokStatusBadge.textContent = "Verified ✓";
    byokStatusBadge.className = "status-pill confirmed";
    vlmConfigHint.textContent = `Key verified in ${storageText}. Direct browser → ${provider} (backend uninvolved).`;
    vlmConfigHint.className = "cal-status";
  } else if (verifiedState === "err") {
    byokStatusBadge.textContent = "Check Failed";
    byokStatusBadge.className = "status-pill error";
    vlmConfigHint.textContent = `Provider validation failed for current key in ${storageText}. Re-check key and click Validate & Test Key.`;
    vlmConfigHint.className = "cal-status error";
  } else {
    vlmApiKeyEl.placeholder = `Stored in ${storageText}`;
    byokStatusBadge.textContent = "Format Valid";
    byokStatusBadge.className = "status-pill reading";
    vlmConfigHint.textContent = `Key stored in ${storageText}. Direct browser execution ready (click Validate & Test Key to confirm with provider).`;
    vlmConfigHint.className = "cal-status";
  }

  providerReadout.textContent = `Provider: ${provider} (${getEffectiveModel()})`;
}

function syncProviderInputs(): void {
  const provider = settings.provider;
  keyStorageModeEl.value = settings.keyStorageMode;
  vlmProviderEl.value = provider;

  const defaults = serverConfig?.providers[provider];
  vlmModelEl.value = settings.models[provider] ?? defaults?.defaultModel ?? DEFAULT_PROVIDER_MODELS[provider];
  vlmModelEl.placeholder = defaults?.defaultModel ?? DEFAULT_PROVIDER_MODELS[provider];

  vlmBaseUrlEl.value = settings.baseUrls[provider] ?? defaults?.defaultBaseUrl ?? DEFAULT_PROVIDER_URLS[provider];
  vlmBaseUrlEl.placeholder = defaults?.defaultBaseUrl ?? DEFAULT_PROVIDER_URLS[provider];

  vlmApiKeyEl.value = getActiveApiKey(provider);
  refreshProviderStatusHint();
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

function reconnectOverlayStream(): void {
  if (obsEs) {
    obsEs.close();
    obsEs = null;
  }
  const q = new URLSearchParams({ role: "control", table: settings.tableId }).toString();
  const es = new EventSource(`/api/overlay/stream?${q}`);
  es.addEventListener("state", (ev) => {
    try {
      renderObsStatus(JSON.parse((ev as MessageEvent<string>).data) as OverlayControlSnapshot);
    } catch {
      // Ignore malformed SSE payload
    }
  });
  es.onerror = () => {
    if (obsEs === es) {
      es.close();
      obsEs = null;
      window.setTimeout(reconnectOverlayStream, 2000);
    }
  };
  obsEs = es;
}

async function syncOverlayConfigToServer(): Promise<void> {
  try {
    const res = await fetch("/api/overlay/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...settings.obsConfig, tableId: settings.tableId }),
    });
    if (res.ok) {
      renderObsStatus((await res.json()) as OverlayControlSnapshot);
    }
  } catch {
    // Ignore transient network errors
  }
}

async function syncActiveSeatsToOverlay(): Promise<void> {
  const ordered = Array.from(activeSessions.values()).map((sess) => ({
    seat_id: sess.seatId,
    camera_id: sess.cameraId,
    player_name: sess.playerName,
    camera_connected: sess.connected,
  }));
  try {
    const res = await fetch("/api/overlay/seats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tableId: settings.tableId, seats: ordered }),
    });
    if (res.ok) {
      renderObsStatus((await res.json()) as OverlayControlSnapshot);
    }
  } catch {
    // Ignore transient network errors
  }
}

function buildCameraTileElements(cam: DiscoveredCamera, seatName: string): CameraTileElements {
  const root = document.createElement("div");
  root.className = "cam-tile";
  root.innerHTML = `
    <div class="cam-tile-head">
      <div class="cam-tile-title">
        <strong class="seat-label"></strong>
        <span class="cam-hw-label"></span>
      </div>
      <span class="status-pill">Starting</span>
    </div>
    <div class="cam-canvas-wrap">
      <canvas class="cam-canvas" width="640" height="360"></canvas>
    </div>
    <div class="cam-tile-actions">
      <div class="hint-inline">
        <span class="fps-text">-- FPS</span> · <span class="mad-text">MAD 0.0</span>
      </div>
      <div class="btn-row">
        <button class="btn secondary small roi-btn">Set Zone</button>
        <button class="btn secondary small clear-roi-btn">Full Frame</button>
        <button class="btn secondary small freeze-btn" disabled>Freeze</button>
        <button class="btn primary small identify-btn" disabled>Capture AI</button>
        <button class="btn secondary small reset-btn">Reset</button>
      </div>
    </div>
    <div class="cam-lighting-bar">
      <label class="cam-light-ctrl" title="Software shadow lift brightens dark cards cupped inside hands without blowing out highlights">
        <span>Shadow Lift</span>
        <input class="shadow-boost-slider" type="range" min="0" max="100" step="5" value="0" />
        <span class="shadow-boost-val">0%</span>
      </label>
      <label class="cam-light-ctrl" title="Hardware webcam brightness (supported UVC cameras)">
        <span>Cam Bright</span>
        <input class="hw-bright-slider" type="range" min="-64" max="64" step="1" value="0" disabled />
        <span class="hw-bright-val">N/A</span>
      </label>
      <button class="btn secondary small torch-btn" type="button" disabled title="No LED flash on this camera — use Shadow Lift or Cam Bright">🔦 Flash</button>
    </div>
    <div class="cam-tile-footer">
      <div class="cam-crop-box">
        <canvas class="cam-crop-thumb" width="116" height="76" tabindex="0" role="button" aria-label="Inspect captured frame sent to AI"></canvas>
        <span class="crop-caption">No peel yet</span>
      </div>
      <div class="cam-tile-meta">
        <div class="card-slots"></div>
        <p class="hint notes-text">Initializing camera...</p>
      </div>
    </div>
  `;

  (root.querySelector(".seat-label") as HTMLElement).textContent = seatName;
  (root.querySelector(".cam-hw-label") as HTMLElement).textContent = cam.label;

  return {
    root,
    canvas: root.querySelector(".cam-canvas") as HTMLCanvasElement,
    cropCanvas: root.querySelector(".cam-crop-thumb") as HTMLCanvasElement,
    cropCaptionEl: root.querySelector(".crop-caption") as HTMLSpanElement,
    statusBadge: root.querySelector(".status-pill") as HTMLSpanElement,
    fpsText: root.querySelector(".fps-text") as HTMLSpanElement,
    madText: root.querySelector(".mad-text") as HTMLSpanElement,
    cardsRow: root.querySelector(".card-slots") as HTMLDivElement,
    notesText: root.querySelector(".notes-text") as HTMLParagraphElement,
    roiBtn: root.querySelector(".roi-btn") as HTMLButtonElement,
    clearRoiBtn: root.querySelector(".clear-roi-btn") as HTMLButtonElement,
    identifyBtn: root.querySelector(".identify-btn") as HTMLButtonElement,
    resetBtn: root.querySelector(".reset-btn") as HTMLButtonElement,
    freezeBtn: root.querySelector(".freeze-btn") as HTMLButtonElement,
    shadowSlider: root.querySelector(".shadow-boost-slider") as HTMLInputElement,
    shadowValueEl: root.querySelector(".shadow-boost-val") as HTMLSpanElement,
    hwBrightSlider: root.querySelector(".hw-bright-slider") as HTMLInputElement,
    hwBrightValueEl: root.querySelector(".hw-bright-val") as HTMLSpanElement,
    torchBtn: root.querySelector(".torch-btn") as HTMLButtonElement,
  };
}

function getCameraPref(deviceId: string, index: number): CameraPref {
  if (!settings.cameras[deviceId]) {
    settings.cameras[deviceId] = {
      enabled: false,
      playerName: `Seat ${index + 1}`,
      roiNorm: [0.15, 0.35, 0.85, 0.98],
    };
  }
  return settings.cameras[deviceId];
}

function updateTopCameraCount(): void {
  camerasCountReadout.textContent = `${activeSessions.size} / ${discoveredCameras.length} Cameras Active`;
  emptyGridHint.hidden = activeSessions.size > 0;
}

function renderDeviceChooser(): void {
  cameraDevicesList.innerHTML = "";
  if (discoveredCameras.length === 0) {
    cameraDevicesList.innerHTML = `<div class="empty-cards">No cameras discovered yet. Click <strong>Allow / Refresh Cameras</strong> and grant access.</div>`;
    updateTopCameraCount();
    return;
  }

  discoveredCameras.forEach((cam, idx) => {
    const pref = getCameraPref(cam.deviceId, idx);
    const session = activeSessions.get(cam.deviceId);
    const row = document.createElement("div");
    row.className = "device-row";

    const toggleLabel = document.createElement("label");
    toggleLabel.className = "device-toggle";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = pref.enabled;
    checkbox.addEventListener("change", () => {
      pref.enabled = checkbox.checked;
      saveSettings();
      void reconcileCameraSessions();
    });
    const toggleText = document.createElement("span");
    toggleText.textContent = pref.enabled ? "Using" : "Off";
    toggleLabel.appendChild(checkbox);
    toggleLabel.appendChild(toggleText);

    const nameEl = document.createElement("div");
    nameEl.className = "device-name";
    nameEl.textContent = cam.label;
    nameEl.title = cam.label;

    const seatInput = document.createElement("input");
    seatInput.type = "text";
    seatInput.value = pref.playerName;
    seatInput.placeholder = `Seat ${idx + 1}`;
    seatInput.addEventListener("change", () => {
      pref.playerName = seatInput.value.trim() || `Seat ${idx + 1}`;
      saveSettings();
      if (session) {
        session.setPlayerName(pref.playerName);
      }
      void syncActiveSeatsToOverlay();
    });

    const badge = document.createElement("span");
    if (!pref.enabled) {
      badge.className = "status-pill";
      badge.textContent = "Not Used";
    } else if (session?.lastError) {
      badge.className = "status-pill error";
      badge.textContent = "Busy / Error";
    } else if (session?.connected) {
      badge.className = "status-pill confirmed";
      badge.textContent = "Active";
    } else {
      badge.className = "status-pill reading";
      badge.textContent = "Starting";
    }

    row.appendChild(toggleLabel);
    row.appendChild(nameEl);
    row.appendChild(seatInput);
    row.appendChild(badge);
    cameraDevicesList.appendChild(row);
  });

  updateTopCameraCount();
}

async function reconcileCameraSessions(): Promise<void> {
  const validIds = new Set(discoveredCameras.map((c) => c.deviceId));

  // Stop removed or disabled sessions first so hardware devices are freed cleanly
  for (const [devId, session] of Array.from(activeSessions.entries())) {
    const pref = settings.cameras[devId];
    if (!validIds.has(devId) || !pref?.enabled) {
      session.stop();
      camerasGrid.querySelector(`[data-device-id="${CSS.escape(devId)}"]`)?.remove();
      activeSessions.delete(devId);
    }
  }

  // Start newly enabled cameras in order
  let seatCounter = 0;
  for (let idx = 0; idx < discoveredCameras.length; idx++) {
    const cam = discoveredCameras[idx];
    const pref = getCameraPref(cam.deviceId, idx);
    if (!pref.enabled) continue;
    seatCounter++;

    if (activeSessions.has(cam.deviceId)) continue;

    const seatId = `seat_${String(seatCounter).padStart(2, "0")}`;
    const cameraId = `camera_${String(seatCounter).padStart(2, "0")}`;
    const tileUi = buildCameraTileElements(cam, pref.playerName);
    tileUi.root.dataset.deviceId = cam.deviceId;
    camerasGrid.appendChild(tileUi.root);

    const session = new BrowserCameraSession(
      {
        deviceId: cam.deviceId,
        deviceLabel: cam.label,
        seatId,
        cameraId,
        playerName: pref.playerName,
        roiNorm: pref.roiNorm,
        sensitivity: settings.sensitivity,
        shadowBoost: pref.shadowBoost,
        hwBrightness: pref.hwBrightness,
      },
      tileUi,
      {
        getConfig: () => ({
          tableId: settings.tableId,
          provider: settings.provider,
          model: getEffectiveModel(),
          baseUrl: getEffectiveBaseUrl(),
          apiKey: vlmApiKeyEl.value.trim() || getActiveApiKey() || undefined,
          autoSendObs: settings.autoSendObs,
          autoSettle: settings.autoSettle,
          cardGate: settings.cardGate,
        }),
        getRecognizer: () => cvRecognizer,
        onRoiChange: (devId, roiNorm) => {
          if (settings.cameras[devId]) {
            settings.cameras[devId].roiNorm = roiNorm;
            saveSettings();
          }
        },
        onLightingChange: (devId, shadowBoost, hwBrightness) => {
          if (settings.cameras[devId]) {
            settings.cameras[devId].shadowBoost = shadowBoost;
            if (typeof hwBrightness === "number") {
              settings.cameras[devId].hwBrightness = hwBrightness;
            }
            saveSettings();
          }
        },
        onResult: (_seatId, _cards, durationMs) => {
          if (typeof durationMs === "number") {
            aiMsReadout.textContent = `AI: ${durationMs.toFixed(0)} ms`;
          }
        },
        onError: (_seatId, message) => {
          vlmConfigHint.textContent = message;
          vlmConfigHint.className = "cal-status error";
        },
        onInspectCapture: (info) => {
          openCaptureModal(info);
        },
        onCaptureUpdated: (info) => {
          if (!captureModal.hidden && activeModalImageUrl === info.imageDataUrl) {
            renderCaptureModalInfo(info);
          }
        },
      }
    );

    activeSessions.set(cam.deviceId, session);
    renderDeviceChooser();
    try {
      await session.start();
    } catch {
      // Tile already displays detailed camera error message
    }
    renderDeviceChooser();
  }

  renderDeviceChooser();
  await syncActiveSeatsToOverlay();
}

async function requestCameraPermissionsAndList(): Promise<void> {
  if (!navigator.mediaDevices?.getUserMedia || !navigator.mediaDevices?.enumerateDevices) {
    permStatusBadge.className = "status-pill error";
    permStatusBadge.textContent = "HTTPS Required";
    permStatusHint.textContent = window.isSecureContext
      ? "This browser does not support webcam access."
      : "Browsers require HTTPS to access cameras on internet domains.";
    return;
  }

  permStatusBadge.className = "status-pill reading";
  permStatusBadge.textContent = "Waiting for Permission...";

  // Probe permission only if no active session is already streaming (avoids conflicting with active tracks)
  let probe: MediaStream | null = null;
  try {
    if (activeSessions.size === 0) {
      probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    }
    const allDevices = await navigator.mediaDevices.enumerateDevices();
    probe?.getTracks().forEach((t) => t.stop());
    probe = null;

    const videos = allDevices.filter((d) => d.kind === "videoinput" && d.deviceId);
    const labelCounts = new Map<string, number>();
    for (const v of videos) {
      if (v.label) labelCounts.set(v.label, (labelCounts.get(v.label) ?? 0) + 1);
    }
    const seen = new Map<string, number>();
    discoveredCameras = videos.map((v, idx) => {
      let label = v.label || `USB Camera #${idx + 1}`;
      if (v.label && (labelCounts.get(v.label) ?? 0) > 1) {
        const n = (seen.get(v.label) ?? 0) + 1;
        seen.set(v.label, n);
        label = `${v.label} (#${n})`;
      }
      return { deviceId: v.deviceId, label };
    });

    permStatusBadge.className = "status-pill confirmed";
    permStatusBadge.textContent = `${discoveredCameras.length} Found`;
    permStatusHint.textContent =
      discoveredCameras.length > 0
        ? "Toggle the checkboxes below to choose which cameras to use for your poker seats."
        : "Permission granted, but no webcams were detected on this device.";

    saveSettings();
    await reconcileCameraSessions();
  } catch (err) {
    probe?.getTracks().forEach((t) => t.stop());
    permStatusBadge.className = "status-pill error";
    permStatusBadge.textContent = "Permission Needed";
    const msg = err instanceof Error ? err.message : String(err);
    permStatusHint.textContent = `Click "Allow / Refresh Cameras" to grant camera permission (${msg}).`;
    renderDeviceChooser();
  }
}

// Event listeners
allowCamerasBtn.addEventListener("click", () => {
  void requestCameraPermissionsAndList();
});

enableAllCamsBtn.addEventListener("click", () => {
  discoveredCameras.forEach((cam, idx) => {
    getCameraPref(cam.deviceId, idx).enabled = true;
  });
  saveSettings();
  void reconcileCameraSessions();
});

disableAllCamsBtn.addEventListener("click", () => {
  discoveredCameras.forEach((cam, idx) => {
    getCameraPref(cam.deviceId, idx).enabled = false;
  });
  saveSettings();
  void reconcileCameraSessions();
});

resetAllBtn.addEventListener("click", () => {
  for (const s of activeSessions.values()) {
    s.resetHand();
  }
  if (settings.autoSendObs) {
    void fetch("/api/overlay/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tableId: settings.tableId, immediate: false }),
    });
  }
});

autoSettleEl.addEventListener("change", () => {
  settings.autoSettle = autoSettleEl.checked;
  saveSettings();
});

cardGateEl.addEventListener("change", () => {
  settings.cardGate = cardGateEl.checked;
  saveSettings();
});

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async () => {
    const dataUrl = typeof reader.result === "string" ? reader.result : "";
    if (!dataUrl) return;
    aiMsReadout.textContent = "AI: Reading...";
    try {
      const result = await dispatchRecognitionRequest({
        imageDataUrl: dataUrl,
        tableId: settings.tableId,
        seatId: "seat_01",
        cameraId: "test_upload",
        playerName: "Test Upload",
        provider: settings.provider,
        model: getEffectiveModel(),
        baseUrl: getEffectiveBaseUrl(),
        apiKey: vlmApiKeyEl.value.trim() || getActiveApiKey() || undefined,
        publishToOverlay: settings.autoSendObs,
      });
      aiMsReadout.textContent = `AI: ${result.durationMs.toFixed(0)} ms`;
      const summary =
        result.cards.length > 0
          ? result.cards.map((c) => `${c.rank}${SUIT_UNICODE[c.suit]}`).join(" ")
          : "No readable cards";
      obsCopyHint.textContent = `Test image (${result.via}): ${summary}`;
      obsCopyHint.className = "cal-status";
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      obsCopyHint.textContent = msg;
      obsCopyHint.className = "cal-status error";
      vlmConfigHint.textContent = msg;
      vlmConfigHint.className = "cal-status error";
    }
  };
  reader.readAsDataURL(file);
});

function makeScopedRoomId(): string {
  const rand = makeRoomId().slice(4);
  if (currentUser?.defaultTableId) {
    return `${currentUser.defaultTableId.slice(0, 10)}_${rand.slice(0, 4)}`;
  }
  return `tbl_${rand}`;
}

tableIdInput.addEventListener("change", () => {
  void (async () => {
    const prev = settings.tableId;
    const cleaned = tableIdInput.value.trim().replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 48);
    settings.tableId = cleaned || makeScopedRoomId();
    const ok = await refreshObsToken();
    if (!ok) {
      settings.tableId = prev;
      tableIdInput.value = prev;
      return;
    }
    saveSettings();
    reconnectOverlayStream();
    await syncOverlayConfigToServer();
    await syncActiveSeatsToOverlay();
  })();
});

newTableBtn.addEventListener("click", () => {
  void (async () => {
    settings.tableId = makeScopedRoomId();
    tableIdInput.value = settings.tableId;
    obsCopyHint.textContent = "";
    await refreshObsToken();
    saveSettings();
    reconnectOverlayStream();
    await syncOverlayConfigToServer();
    await syncActiveSeatsToOverlay();
  })();
});

logoutBtn.addEventListener("click", () => {
  void (async () => {
    for (const s of activeSessions.values()) {
      s.stop();
    }
    await fetch("/auth/logout", { method: "POST" });
    window.location.href = "/login";
  })();
});

clearObsBtn.addEventListener("click", () => {
  void fetch("/api/overlay/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tableId: settings.tableId, immediate: true }),
  });
});

copyObsUrlBtn.addEventListener("click", async () => {
  const url = buildOverlayUrl();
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
    ...settings.obsConfig,
    delaySec: Math.max(0, Math.min(600, Number(obsDelaySecEl.value) || 0)),
    position: obsPositionEl.value as OverlayPosition,
    scale: Number(obsScaleEl.value) || 1,
    fourColor: obsFourColorEl.checked,
    showFoldedBacks: obsShowBacksEl.checked,
  };
  saveSettings();
  void syncOverlayConfigToServer();
}

obsDelaySecEl.addEventListener("change", readObsConfigFromInputs);
obsPositionEl.addEventListener("change", readObsConfigFromInputs);
obsScaleEl.addEventListener("change", readObsConfigFromInputs);
obsFourColorEl.addEventListener("change", readObsConfigFromInputs);
obsShowBacksEl.addEventListener("change", readObsConfigFromInputs);
autoSendObsEl.addEventListener("change", () => {
  settings.autoSendObs = autoSendObsEl.checked;
  saveSettings();
});

keyStorageModeEl.addEventListener("change", () => {
  const mode = keyStorageModeEl.value;
  settings.keyStorageMode = mode === "session" || mode === "local" ? mode : "memory";
  const currentKey = vlmApiKeyEl.value.trim();
  if (currentKey) {
    inMemoryApiKeys[settings.provider] = currentKey;
  }
  persistByokKeys();
  saveSettings();
  refreshProviderStatusHint();
});

vlmProviderEl.addEventListener("change", () => {
  settings.provider = vlmProviderEl.value as VlmProvider;
  saveSettings();
  syncProviderInputs();
});

vlmModelEl.addEventListener("input", () => {
  const val = vlmModelEl.value.trim();
  if (val) settings.models[settings.provider] = val;
  else delete settings.models[settings.provider];
  saveSettings();
  refreshProviderStatusHint();
});

vlmBaseUrlEl.addEventListener("input", () => {
  const val = vlmBaseUrlEl.value.trim();
  if (val) settings.baseUrls[settings.provider] = val;
  else delete settings.baseUrls[settings.provider];
  saveSettings();
  refreshProviderStatusHint();
});

vlmApiKeyEl.addEventListener("input", () => {
  const val = vlmApiKeyEl.value.trim();
  if (val) {
    inMemoryApiKeys[settings.provider] = val;
  } else {
    delete inMemoryApiKeys[settings.provider];
  }
  persistByokKeys();
  refreshProviderStatusHint();
});

testAiBtn.addEventListener("click", async () => {
  const provider = settings.provider;
  const baseUrl = getEffectiveBaseUrl();
  const key = vlmApiKeyEl.value.trim();
  if (key) {
    inMemoryApiKeys[provider] = key;
    persistByokKeys();
  }
  vlmConfigHint.textContent = "Validating key & testing direct browser connection...";
  vlmConfigHint.className = "cal-status";
  byokStatusBadge.textContent = "Testing...";
  byokStatusBadge.className = "status-pill reading";

  const res = await testBrowserLlmConnection({
    provider,
    baseUrl,
    apiKey: key || undefined,
  });
  verifiedKeySignatures.set(getKeySignature(provider, baseUrl, key), res.ok ? "ok" : "err");
  refreshProviderStatusHint();
  vlmConfigHint.textContent = res.message;
  vlmConfigHint.className = res.ok ? "cal-status" : "cal-status error";
});

clearKeysBtn.addEventListener("click", () => {
  for (const k of Object.keys(inMemoryApiKeys) as VlmProvider[]) {
    delete inMemoryApiKeys[k];
  }
  verifiedKeySignatures.clear();
  vlmApiKeyEl.value = "";
  try {
    sessionStorage.removeItem(SESSION_BYOK_KEY);
    localStorage.removeItem(LOCAL_BYOK_KEY);
  } catch {
    // Ignore storage errors
  }
  persistByokKeys();
  refreshProviderStatusHint();
  vlmConfigHint.textContent = "Cleared all BYOK API keys from browser memory and web storage.";
});

motionSensitivityEl.addEventListener("change", () => {
  settings.sensitivity = motionSensitivityEl.value as MotionSensitivity;
  for (const s of activeSessions.values()) {
    s.applySensitivity(settings.sensitivity);
  }
  saveSettings();
});

// Boot
void (async () => {
  try {
    const meRes = await fetch("/api/auth/me");
    if (meRes.status === 401) {
      window.location.href = "/login";
      return;
    }
    if (meRes.ok) {
      const me = (await meRes.json()) as {
        authEnabled?: boolean;
        user?: AuthUserInfo | null;
      };
      authEnabled = Boolean(me.authEnabled);
      const user = me.user ?? null;
      currentUser = user;
      if (authEnabled && user) {
        authUserPill.hidden = false;
        authUserName.textContent = `${user.name} (${user.provider})`;
        if (user.avatarUrl) {
          authAvatarImg.src = user.avatarUrl;
          authAvatarImg.hidden = false;
        }
        const urlTable = new URLSearchParams(window.location.search).get("table")?.trim();
        const userBoundKey = `poker-stream:user-table:${user.id}`;
        if (!urlTable && !localStorage.getItem(userBoundKey)) {
          settings.tableId = user.defaultTableId;
          localStorage.setItem(userBoundKey, settings.tableId);
          saveSettings();
        }
      }
    }
  } catch {
    // Allow offline boot fallback check below
  }

  tableIdInput.value = settings.tableId;
  autoSettleEl.checked = settings.autoSettle;
  cardGateEl.checked = settings.cardGate;
  autoSendObsEl.checked = settings.autoSendObs;
  obsDelaySecEl.value = String(settings.obsConfig.delaySec);
  obsPositionEl.value = settings.obsConfig.position;
  obsScaleEl.value = String(settings.obsConfig.scale);
  obsFourColorEl.checked = settings.obsConfig.fourColor;
  obsShowBacksEl.checked = settings.obsConfig.showFoldedBacks;
  motionSensitivityEl.value = settings.sensitivity;
  keyStorageModeEl.value = settings.keyStorageMode;
  await refreshObsToken();
  updateOverlayLinks();

  try {
    const [cfgRes, tplRes] = await Promise.all([fetch("/api/vlm/config"), fetch("/api/templates")]);
    if (cfgRes.ok) {
      serverConfig = (await cfgRes.json()) as VlmConfigSummary;
    }
    if (tplRes.ok) {
      const payload = (await tplRes.json()) as TemplatePayload;
      const lib = new TemplateLibrary(cvCfg.recognizer, payload);
      cvRecognizer = new CardRecognizer(cvCfg.recognizer, lib, cvCfg.detector);
    }
  } catch {
    // Ignore transient boot fetch failures
  }

  syncProviderInputs();
  await syncOverlayConfigToServer();
  reconnectOverlayStream();

  navigator.mediaDevices?.addEventListener?.("devicechange", () => {
    void requestCameraPermissionsAndList();
  });
  await requestCameraPermissionsAndList();
})();
