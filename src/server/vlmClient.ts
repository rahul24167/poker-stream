import {
  DEFAULT_CLOUD_TIMEOUT_MS,
  DEFAULT_LOCAL_TIMEOUT_MS,
  executeDirectVlmIdentify,
  isLocalEndpoint,
  parseImageBase64Payload,
  trimTrailingSlashes,
  type FetchLike,
} from "../vlm/clientCore.js";
import type {
  VlmConfigSummary,
  VlmIdentifyRequest,
  VlmIdentifyResponse,
  VlmProvider,
} from "../vlm/types.js";

export { parseImageBase64Payload, type FetchLike };

export interface VlmClientOptions {
  fetchFn?: FetchLike;
  env?: NodeJS.ProcessEnv;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export function getVlmConfigSummary(env: NodeJS.ProcessEnv = process.env): VlmConfigSummary {
  const rawProvider = (env.VLM_PROVIDER ?? "").toLowerCase();
  const hasGeminiKey = Boolean(env.GEMINI_API_KEY?.trim());
  const hasOpenaiKey = Boolean(env.OPENAI_API_KEY?.trim());
  const hasAnthropicKey = Boolean(env.ANTHROPIC_API_KEY?.trim());

  let defaultProvider: VlmProvider = "ollama";
  if (
    rawProvider === "gemini" ||
    rawProvider === "ollama" ||
    rawProvider === "openai" ||
    rawProvider === "anthropic" ||
    rawProvider === "custom"
  ) {
    defaultProvider = rawProvider;
  } else if (hasGeminiKey) {
    defaultProvider = "gemini";
  } else if (hasOpenaiKey) {
    defaultProvider = "openai";
  } else if (hasAnthropicKey) {
    defaultProvider = "anthropic";
  }

  return {
    defaultProvider,
    hasGeminiKey,
    hasOpenaiKey,
    hasAnthropicKey,
    providers: {
      openai: {
        defaultModel: env.OPENAI_MODEL?.trim() || "gpt-4o-mini",
        defaultBaseUrl: trimTrailingSlashes(
          env.OPENAI_BASE_URL?.trim() || "https://api.openai.com/v1"
        ),
        requiresApiKey: true,
      },
      anthropic: {
        defaultModel: env.ANTHROPIC_MODEL?.trim() || "claude-sonnet-4-20250514",
        defaultBaseUrl: trimTrailingSlashes(
          env.ANTHROPIC_BASE_URL?.trim() || "https://api.anthropic.com"
        ),
        requiresApiKey: true,
      },
      gemini: {
        defaultModel: env.GEMINI_MODEL?.trim() || "gemini-2.5-flash",
        defaultBaseUrl: trimTrailingSlashes(
          env.GEMINI_BASE_URL?.trim() || "https://generativelanguage.googleapis.com"
        ),
        requiresApiKey: true,
      },
      custom: {
        defaultModel: "gpt-4o-mini",
        defaultBaseUrl: "https://openrouter.ai/api/v1",
        requiresApiKey: false,
      },
      ollama: {
        defaultModel: env.OLLAMA_MODEL?.trim() || "qwen2.5vl:3b",
        defaultBaseUrl: trimTrailingSlashes(
          env.OLLAMA_BASE_URL?.trim() || "http://127.0.0.1:11434"
        ),
        requiresApiKey: false,
      },
    },
  };
}

export async function identifyCardsWithVlm(
  req: VlmIdentifyRequest,
  opts: VlmClientOptions = {}
): Promise<VlmIdentifyResponse> {
  const env = opts.env ?? process.env;
  const summary = getVlmConfigSummary(env);

  const provider: VlmProvider = req.provider ?? summary.defaultProvider;
  if (
    provider !== "gemini" &&
    provider !== "ollama" &&
    provider !== "openai" &&
    provider !== "anthropic" &&
    provider !== "custom"
  ) {
    throw new Error(`Unsupported VLM provider: ${String(provider)}`);
  }

  const defaults = summary.providers[provider];
  const model = req.model?.trim() || defaults.defaultModel;
  const baseUrl = trimTrailingSlashes(req.baseUrl?.trim() || defaults.defaultBaseUrl);
  const envTimeout = Number(env.VLM_TIMEOUT_MS);
  const defaultTimeout =
    provider === "ollama" || isLocalEndpoint(baseUrl)
      ? DEFAULT_LOCAL_TIMEOUT_MS
      : DEFAULT_CLOUD_TIMEOUT_MS;
  const timeoutMs =
    opts.timeoutMs ?? (Number.isFinite(envTimeout) && envTimeout > 0 ? envTimeout : defaultTimeout);

  let apiKey = req.apiKey?.trim() || "";
  if (provider === "gemini") {
    apiKey = apiKey || env.GEMINI_API_KEY?.trim() || "";
  } else if (provider === "anthropic") {
    apiKey = apiKey || env.ANTHROPIC_API_KEY?.trim() || "";
  } else if (provider === "openai" || provider === "custom") {
    apiKey = apiKey || env.OPENAI_API_KEY?.trim() || "";
  }

  return executeDirectVlmIdentify(
    {
      ...req,
      provider,
      model,
      baseUrl,
      apiKey,
    },
    {
      fetchFn: opts.fetchFn ?? globalThis.fetch,
      timeoutMs,
      signal: opts.signal,
    }
  );
}
