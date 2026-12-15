import {
  executeDirectVlmIdentify,
  isLocalEndpoint,
  trimTrailingSlashes,
} from "../vlm/clientCore.js";
import type { VlmCardResult, VlmProvider } from "../vlm/types.js";

export type LlmRouteMode = "direct" | "server";

export interface DispatchRecognitionOptions {
  imageDataUrl: string;
  tableId: string;
  seatId: string;
  cameraId: string;
  playerName: string;
  provider: VlmProvider;
  model: string;
  baseUrl: string;
  apiKey?: string;
  hasServerKey: boolean;
  routeMode: LlmRouteMode;
  publishToOverlay: boolean;
  signal?: AbortSignal;
}

export interface DispatchRecognitionResult {
  cards: VlmCardResult[];
  notes: string;
  durationMs: number;
  via: "browser-direct" | "server-relay";
}

function isNetworkOrCorsError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  const msg = err.message.toLowerCase();
  return (
    err.name === "TypeError" ||
    msg.includes("failed to fetch") ||
    msg.includes("networkerror") ||
    msg.includes("load failed") ||
    msg.includes("cors")
  );
}

/**
 * Dispatch card recognition either directly from the visitor's browser (to their local
 * Ollama/LM Studio or direct to Gemini/OpenAI using their device-stored API key),
 * or via the app server relay when configured to use a server-held key.
 */
export async function dispatchRecognitionRequest(
  opts: DispatchRecognitionOptions
): Promise<DispatchRecognitionResult> {
  const cleanBase = trimTrailingSlashes(opts.baseUrl.trim());
  const hasUserKey = Boolean(opts.apiKey?.trim());
  const isLocalTarget = opts.provider === "ollama" || isLocalEndpoint(cleanBase);

  const shouldUseDirect =
    opts.routeMode === "direct" && (isLocalTarget || hasUserKey || !opts.hasServerKey);

  if (shouldUseDirect) {
    try {
      const result = await executeDirectVlmIdentify(
        {
          imageBase64: opts.imageDataUrl,
          provider: opts.provider,
          model: opts.model,
          baseUrl: cleanBase,
          apiKey: opts.apiKey,
          maxCards: 2,
        },
        { signal: opts.signal }
      );

      if (opts.publishToOverlay && result.cards.length > 0) {
        await fetch("/api/overlay/publish", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: opts.signal,
          body: JSON.stringify({
            tableId: opts.tableId,
            seatId: opts.seatId,
            cameraId: opts.cameraId,
            playerName: opts.playerName,
            cards: result.cards,
          }),
        });
      }

      return {
        cards: result.cards,
        notes: result.notes,
        durationMs: result.durationMs,
        via: "browser-direct",
      };
    } catch (err) {
      if (isLocalTarget && isNetworkOrCorsError(err)) {
        throw new Error(
          `Cannot reach local model at ${cleanBase} from browser. Enable CORS on your device (OLLAMA_ORIGINS="*" ollama serve) or switch Execution to "Via App Server".`
        );
      }
      throw err;
    }
  }

  const res = await fetch("/api/recognition/events", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: opts.signal,
    body: JSON.stringify({
      event_id: `evt_${Date.now()}_${opts.seatId}`,
      table_id: opts.tableId,
      seat_id: opts.seatId,
      camera_id: opts.cameraId,
      playerName: opts.playerName,
      timestamp: new Date().toISOString(),
      image: opts.imageDataUrl,
      provider: opts.provider,
      model: opts.model,
      baseUrl: cleanBase,
      apiKey: opts.apiKey?.trim() || undefined,
      maxCards: 2,
      publishToOverlay: opts.publishToOverlay,
    }),
  });

  const json = (await res.json()) as {
    cards?: VlmCardResult[];
    notes?: string;
    durationMs?: number;
    error?: string;
  };
  if (!res.ok) {
    throw new Error(json.error || `HTTP ${res.status}`);
  }

  return {
    cards: Array.isArray(json.cards) ? json.cards : [],
    notes: json.notes ?? "",
    durationMs: Number(json.durationMs ?? 0),
    via: "server-relay",
  };
}

export async function testBrowserLlmConnection(opts: {
  provider: VlmProvider;
  baseUrl: string;
  apiKey?: string;
  routeMode: LlmRouteMode;
}): Promise<{ ok: boolean; message: string }> {
  const cleanBase = trimTrailingSlashes(opts.baseUrl.trim());
  const isLocalTarget = opts.provider === "ollama" || isLocalEndpoint(cleanBase);

  if (opts.routeMode === "server" && !isLocalTarget) {
    const res = await fetch("/api/vlm/config");
    return res.ok
      ? { ok: true, message: "Server relay reachable." }
      : { ok: false, message: `Server returned HTTP ${res.status}` };
  }

  try {
    if (opts.provider === "ollama") {
      if (opts.routeMode === "server") {
        const res = await fetch("/api/health");
        return res.ok
          ? { ok: true, message: "Server relay ready for Ollama." }
          : { ok: false, message: `Server HTTP ${res.status}` };
      }
      const res = await fetch(`${cleanBase}/api/tags`);
      if (!res.ok) return { ok: false, message: `Ollama HTTP ${res.status}` };
      const data = (await res.json()) as { models?: Array<{ name?: string }> };
      const count = data.models?.length ?? 0;
      return {
        ok: true,
        message: `Connected directly to Ollama on this device (${count} models loaded).`,
      };
    }

    if (opts.provider === "gemini") {
      const key = opts.apiKey?.trim();
      if (!key) return { ok: false, message: "Enter your Gemini API key first." };
      const base = cleanBase.replace(/\/v1beta$/, "");
      const res = await fetch(`${base}/v1beta/models?key=${encodeURIComponent(key)}`);
      return res.ok
        ? { ok: true, message: "Gemini API key verified directly from your device." }
        : { ok: false, message: `Gemini check failed (HTTP ${res.status}).` };
    }

    const headers: Record<string, string> = {};
    if (opts.apiKey?.trim()) headers.Authorization = `Bearer ${opts.apiKey.trim()}`;
    const modelsUrl = cleanBase.endsWith("/models") ? cleanBase : `${cleanBase}/models`;
    const res = await fetch(modelsUrl, { headers });
    return res.ok
      ? { ok: true, message: `Connected to ${cleanBase}.` }
      : { ok: false, message: `Endpoint check failed (HTTP ${res.status}).` };
  } catch {
    if (isLocalTarget) {
      return {
        ok: false,
        message: `Blocked or offline at ${cleanBase}. Start with OLLAMA_ORIGINS="*" (e.g. OLLAMA_ORIGINS="*" ollama serve) or switch Execution to "Via App Server".`,
      };
    }
    return { ok: false, message: `Network/CORS error reaching ${cleanBase}.` };
  }
}
