import {
  executeDirectVlmIdentify,
  isLocalEndpoint,
  trimTrailingSlashes,
} from "../vlm/clientCore.js";
import type { VlmCardResult, VlmProvider } from "../vlm/types.js";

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
  publishToOverlay: boolean;
  signal?: AbortSignal;
}

export interface DispatchRecognitionResult {
  cards: VlmCardResult[];
  notes: string;
  durationMs: number;
  via: "browser-direct";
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
 * Dispatch card recognition directly from the visitor's browser to the selected
 * AI provider (OpenAI, Anthropic, Gemini, custom OpenAI-compatible, or local Ollama).
 * The backend is never involved in AI processing and never receives or stores API keys.
 */
export async function dispatchRecognitionRequest(
  opts: DispatchRecognitionOptions
): Promise<DispatchRecognitionResult> {
  const cleanBase = trimTrailingSlashes(opts.baseUrl.trim());
  const formatCheck = validateByokKeyFormat(opts.provider, cleanBase, opts.apiKey);
  if (!formatCheck.valid) {
    throw new Error(formatCheck.reason);
  }

  try {
    const result = await executeDirectVlmIdentify(
      {
        imageBase64: opts.imageDataUrl,
        provider: opts.provider,
        model: opts.model,
        baseUrl: cleanBase,
        apiKey: opts.apiKey?.trim() || undefined,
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
    const isLocalTarget = opts.provider === "ollama" || isLocalEndpoint(cleanBase);
    if (isNetworkOrCorsError(err)) {
      if (isLocalTarget) {
        throw new Error(
          `Cannot reach local model at ${cleanBase} from browser. Enable CORS on your device (OLLAMA_ORIGINS="*" ollama serve) and ensure it is running.`
        );
      }
      throw new Error(
        `Browser network/CORS error calling ${cleanBase}. Check your internet connection or provider endpoint.`
      );
    }
    throw err;
  }
}

export type KeyStorageMode = "memory" | "session" | "local";

export interface KeyValidationResult {
  valid: boolean;
  reason: string;
}

export function validateByokKeyFormat(
  provider: VlmProvider,
  baseUrl: string,
  apiKey?: string
): KeyValidationResult {
  const key = (apiKey ?? "").trim();
  const cleanBase = trimTrailingSlashes(baseUrl.trim());
  const isLocal = provider === "ollama" || isLocalEndpoint(cleanBase);

  if (!key) {
    if (isLocal) {
      return { valid: true, reason: "Local endpoint runs directly on your device without an API key." };
    }
    if (provider === "custom") {
      return { valid: false, reason: "Enter your provider API key (stays in browser memory by default)." };
    }
    const label =
      provider === "openai"
        ? "OpenAI"
        : provider === "anthropic"
          ? "Anthropic"
          : "Gemini";
    return {
      valid: false,
      reason: `Enter your ${label} API key (kept in browser memory only; never sent to our backend).`,
    };
  }

  if (/\s/.test(key)) {
    return { valid: false, reason: "API key cannot contain spaces or line breaks." };
  }

  const lower = key.toLowerCase();
  if (
    lower === "test" ||
    lower === "demo" ||
    lower.includes("your-api-key") ||
    lower.includes("your_api_key") ||
    lower.startsWith("sk-your")
  ) {
    return { valid: false, reason: "Replace the placeholder text with a real provider API key." };
  }

  if (provider === "anthropic") {
    if (!key.startsWith("sk-ant-") || key.length < 24) {
      return {
        valid: false,
        reason: "Invalid Anthropic key format (expected sk-ant-... with at least 24 characters).",
      };
    }
  } else if (provider === "gemini") {
    if (!key.startsWith("AIza") || key.length < 25) {
      return {
        valid: false,
        reason: "Invalid Gemini key format (expected AIza... with at least 25 characters).",
      };
    }
  } else if (provider === "openai" && (cleanBase.includes("api.openai.com") || !cleanBase)) {
    if (key.startsWith("sk-ant-")) {
      return {
        valid: false,
        reason: "That looks like an Anthropic key — select Anthropic (Claude) or enter an OpenAI sk-... key.",
      };
    }
    if (key.startsWith("AIza")) {
      return {
        valid: false,
        reason: "That looks like a Gemini key — select Gemini or enter an OpenAI sk-... key.",
      };
    }
    if (!key.startsWith("sk-") || key.length < 20) {
      return {
        valid: false,
        reason: "Invalid OpenAI key format (expected sk-... with at least 20 characters).",
      };
    }
  } else if (!isLocal && key.length < 12) {
    return {
      valid: false,
      reason: "API key appears too short for a remote provider endpoint.",
    };
  }

  return { valid: true, reason: "API key format valid." };
}

export async function testBrowserLlmConnection(opts: {
  provider: VlmProvider;
  baseUrl: string;
  apiKey?: string;
}): Promise<{ ok: boolean; message: string }> {
  const cleanBase = trimTrailingSlashes(opts.baseUrl.trim());
  const isLocalTarget = opts.provider === "ollama" || isLocalEndpoint(cleanBase);

  const check = validateByokKeyFormat(opts.provider, cleanBase, opts.apiKey);
  if (!check.valid) {
    return { ok: false, message: check.reason };
  }

  const key = opts.apiKey?.trim() ?? "";

  try {
    if (opts.provider === "ollama") {
      const res = await fetch(`${cleanBase}/api/tags`);
      if (!res.ok) return { ok: false, message: `Ollama HTTP ${res.status}` };
      const data = (await res.json()) as { models?: Array<{ name?: string }> };
      const count = data.models?.length ?? 0;
      return {
        ok: true,
        message: `Verified ✓ Connected directly to Ollama on your device (${count} models loaded).`,
      };
    }

    if (opts.provider === "gemini") {
      const base = cleanBase.replace(/\/v1beta$/, "");
      const res = await fetch(`${base}/v1beta/models`, {
        headers: { "x-goog-api-key": key },
      });
      return res.ok
        ? {
            ok: true,
            message: "Verified ✓ Gemini API key valid (direct browser execution; backend uninvolved).",
          }
        : { ok: false, message: `Gemini rejected the API key (HTTP ${res.status}).` };
    }

    if (opts.provider === "anthropic") {
      const base = cleanBase.replace(/\/v1\/messages$/, "").replace(/\/v1$/, "");
      const res = await fetch(`${base}/v1/models`, {
        headers: {
          "x-api-key": key,
          "anthropic-version": "2023-06-01",
          "anthropic-dangerous-direct-browser-access": "true",
        },
      });
      if (res.ok) {
        return {
          ok: true,
          message: "Verified ✓ Anthropic API key valid (direct browser execution; backend uninvolved).",
        };
      }
      if (res.status === 401 || res.status === 403) {
        return { ok: false, message: `Anthropic rejected the API key (HTTP ${res.status}).` };
      }
      return { ok: false, message: `Anthropic endpoint check failed (HTTP ${res.status}).` };
    }

    const headers: Record<string, string> = {};
    if (key) headers.Authorization = `Bearer ${key}`;
    const modelsUrl = cleanBase.endsWith("/models") ? cleanBase : `${cleanBase}/models`;
    const res = await fetch(modelsUrl, { headers });
    return res.ok
      ? {
          ok: true,
          message: `Verified ✓ Key valid directly with ${cleanBase} (backend uninvolved).`,
        }
      : { ok: false, message: `Provider rejected key or request (HTTP ${res.status}).` };
  } catch {
    if (isLocalTarget) {
      return {
        ok: false,
        message: `Blocked or offline at ${cleanBase}. Start local server with CORS enabled (e.g. OLLAMA_ORIGINS="*" ollama serve).`,
      };
    }
    return { ok: false, message: `Network/CORS error reaching ${cleanBase} from your browser.` };
  }
}
