import {
  parseAndNormalizeVlmResponse,
  type VlmCardResult,
  type VlmConfigSummary,
  type VlmIdentifyRequest,
  type VlmIdentifyResponse,
  type VlmProvider,
} from "../vlm/types.js";

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface VlmClientOptions {
  fetchFn?: FetchLike;
  env?: NodeJS.ProcessEnv;
  timeoutMs?: number;
  signal?: AbortSignal;
}

const DEFAULT_CLOUD_TIMEOUT_MS = 30_000;
const DEFAULT_LOCAL_TIMEOUT_MS = 180_000;

function trimTrailingSlashes(url: string): string {
  return url.replace(/\/+$/, "");
}

function isLocalEndpoint(url: string): boolean {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "0.0.0.0" || host === "::1";
  } catch {
    return false;
  }
}

export function getVlmConfigSummary(env: NodeJS.ProcessEnv = process.env): VlmConfigSummary {
  const rawProvider = (env.VLM_PROVIDER ?? "").toLowerCase();
  const hasGeminiKey = Boolean(env.GEMINI_API_KEY?.trim());
  const hasOpenaiKey = Boolean(env.OPENAI_API_KEY?.trim());

  let defaultProvider: VlmProvider = "ollama";
  if (rawProvider === "gemini" || rawProvider === "ollama" || rawProvider === "openai") {
    defaultProvider = rawProvider;
  } else if (hasGeminiKey) {
    defaultProvider = "gemini";
  } else if (hasOpenaiKey) {
    defaultProvider = "openai";
  }

  return {
    defaultProvider,
    hasGeminiKey,
    hasOpenaiKey,
    providers: {
      gemini: {
        defaultModel: env.GEMINI_MODEL?.trim() || "gemini-2.5-flash",
        defaultBaseUrl: trimTrailingSlashes(
          env.GEMINI_BASE_URL?.trim() || "https://generativelanguage.googleapis.com"
        ),
        requiresApiKey: true,
      },
      ollama: {
        defaultModel: env.OLLAMA_MODEL?.trim() || "qwen2.5vl:3b",
        defaultBaseUrl: trimTrailingSlashes(
          env.OLLAMA_BASE_URL?.trim() || "http://127.0.0.1:11434"
        ),
        requiresApiKey: false,
      },
      openai: {
        defaultModel: env.OPENAI_MODEL?.trim() || "gpt-4o-mini",
        defaultBaseUrl: trimTrailingSlashes(
          env.OPENAI_BASE_URL?.trim() || "https://api.openai.com/v1"
        ),
        requiresApiKey: true,
      },
    },
  };
}

export function parseImageBase64Payload(imageBase64: string): {
  mimeType: string;
  base64: string;
} {
  const dataUrlMatch = imageBase64.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/s);
  if (dataUrlMatch) {
    return {
      mimeType: dataUrlMatch[1].toLowerCase(),
      base64: dataUrlMatch[2].replace(/\s+/g, ""),
    };
  }

  const clean = imageBase64.replace(/\s+/g, "");
  const header = Buffer.from(clean.slice(0, 24), "base64");
  let mimeType = "image/jpeg";
  if (header.length >= 4 && header[0] === 0x89 && header[1] === 0x50 && header[2] === 0x4e) {
    mimeType = "image/png";
  } else if (
    header.length >= 12 &&
    header.subarray(0, 4).toString("ascii") === "RIFF" &&
    header.subarray(8, 12).toString("ascii") === "WEBP"
  ) {
    mimeType = "image/webp";
  }
  return { mimeType, base64: clean };
}

function buildPokerPrompt(maxCards: number, hint?: string): string {
  const lines = [
    "Inspect this poker table camera crop and identify up to " + maxCards + " playing cards if their corner rank and suit are legible.",
    "Cards may overlap/fan side-by-side, bend into shadow, have glare, or be partially covered by fingers.",
    "1. In \"notes\": count how many card faces are visible, then scan LEFT to RIGHT and state the exact rank, ink color (black or red), and suit shape of EVERY visible card corner (or state clearly if only card backs or empty table are visible).",
    "2. Set \"readableCardFaces\" to true ONLY if at least one card corner index (rank + suit) is clearly legible; false if only patterned card backs, hands, or background objects are visible.",
    "3. Populate \"cards\" from left to right matching \"notes\":",
    "- If \"readableCardFaces\" is false, \"cards\" MUST be an empty array []. Never invent or guess unseen cards.",
    `- If multiple overlapping/fanned cards are visible (up to ${maxCards}), list EVERY clearly legible card from left to right (do not stop after the first card).`,
    "- Suit pips directly below the rank: clubs = black 3-lobed clover, spades = black pointed leaf with stem, diamonds = red 4-point diamond, hearts = red rounded top lobes.",
    "- Ranks: \"10\" has two digits (1 and 0), plus check J vs Q vs K, 6 vs 9, and 3 vs 8.",
    "- confidence must be between 0.0 and 1.0.",
    "- boxNorm (optional) should be [x0, y0, x1, y1] normalized 0.0..1.0 tightly around that card corner index, or null if unsure.",
  ];
  if (hint?.trim()) {
    lines.push(`Additional context: ${hint.trim()}`);
  }
  lines.push("Return ONLY valid JSON matching the schema.");
  return lines.join("\n");
}

const GEMINI_RESPONSE_SCHEMA = {
  type: "OBJECT",
  properties: {
    notes: { type: "STRING" },
    readableCardFaces: { type: "BOOLEAN" },
    cards: {
      type: "ARRAY",
      items: {
        type: "OBJECT",
        properties: {
          rank: {
            type: "STRING",
            enum: ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"],
          },
          suit: {
            type: "STRING",
            enum: ["spades", "hearts", "diamonds", "clubs"],
          },
          confidence: { type: "NUMBER" },
          boxNorm: {
            type: "ARRAY",
            items: { type: "NUMBER" },
            nullable: true,
          },
        },
        required: ["rank", "suit", "confidence"],
      },
    },
  },
  required: ["notes", "readableCardFaces", "cards"],
};

const STANDARD_JSON_SCHEMA = {
  type: "object",
  properties: {
    notes: { type: "string" },
    readableCardFaces: { type: "boolean" },
    cards: {
      type: "array",
      items: {
        type: "object",
        properties: {
          rank: {
            type: "string",
            enum: ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"],
          },
          suit: {
            type: "string",
            enum: ["spades", "hearts", "diamonds", "clubs"],
          },
          confidence: { type: "number" },
          boxNorm: {
            type: ["array", "null"],
            items: { type: "number" },
          },
        },
        required: ["rank", "suit", "confidence"],
      },
    },
  },
  required: ["notes", "readableCardFaces", "cards"],
  additionalProperties: false,
};

async function readErrorBody(res: Response): Promise<string> {
  try {
    const txt = (await res.text()).trim();
    return txt.slice(0, 320);
  } catch {
    return "";
  }
}

function buildAbortSignal(timeoutMs: number, externalSignal?: AbortSignal): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  return externalSignal ? AbortSignal.any([timeoutSignal, externalSignal]) : timeoutSignal;
}

async function callGemini(
  fetchFn: FetchLike,
  baseUrl: string,
  model: string,
  apiKey: string,
  prompt: string,
  mimeType: string,
  base64: string,
  signal: AbortSignal
): Promise<string> {
  const cleanBase = trimTrailingSlashes(baseUrl).replace(/\/v1beta$/, "");
  const endpoint = `${cleanBase}/v1beta/models/${encodeURIComponent(model)}:generateContent`;

  const res = await fetchFn(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey,
    },
    signal,
    body: JSON.stringify({
      contents: [
        {
          parts: [
            { text: prompt },
            {
              inline_data: {
                mime_type: mimeType,
                data: base64,
              },
            },
          ],
        },
      ],
      generationConfig: {
        temperature: 0,
        responseMimeType: "application/json",
        responseJsonSchema: GEMINI_RESPONSE_SCHEMA,
      },
    }),
  });

  if (!res.ok) {
    const detail = await readErrorBody(res);
    throw new Error(`Gemini API HTTP ${res.status}${detail ? `: ${detail}` : ""}`);
  }

  const data = (await res.json()) as {
    candidates?: Array<{
      finishReason?: string;
      content?: { parts?: Array<{ text?: string }> };
    }>;
  };
  const candidate = data.candidates?.[0];
  const text = (candidate?.content?.parts ?? [])
    .map((p) => p.text ?? "")
    .join("")
    .trim();

  if (!text) {
    throw new Error(
      `Gemini returned empty response (finishReason=${candidate?.finishReason ?? "unknown"})`
    );
  }
  return text;
}

async function callOllama(
  fetchFn: FetchLike,
  baseUrl: string,
  model: string,
  prompt: string,
  base64: string,
  signal: AbortSignal
): Promise<string> {
  const endpoint = `${trimTrailingSlashes(baseUrl)}/api/chat`;

  const send = (format: unknown) =>
    fetchFn(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        model,
        stream: false,
        keep_alive: "30m",
        format,
        options: { temperature: 0, num_ctx: 2048 },
        messages: [
          {
            role: "user",
            content: prompt,
            images: [base64],
          },
        ],
      }),
    });

  let res = await send(STANDARD_JSON_SCHEMA);
  if (res.status === 400) {
    // Older Ollama builds may only support format: "json"
    res = await send("json");
  }

  if (!res.ok) {
    const detail = await readErrorBody(res);
    throw new Error(`Ollama API HTTP ${res.status}${detail ? `: ${detail}` : ""}`);
  }

  const data = (await res.json()) as { message?: { content?: string } };
  const text = data.message?.content?.trim() ?? "";
  if (!text) {
    throw new Error("Ollama returned empty message content");
  }
  return text;
}

async function callOpenAiCompatible(
  fetchFn: FetchLike,
  baseUrl: string,
  model: string,
  apiKey: string,
  prompt: string,
  mimeType: string,
  base64: string,
  signal: AbortSignal
): Promise<string> {
  const cleanBase = trimTrailingSlashes(baseUrl);
  const endpoint = cleanBase.endsWith("/chat/completions")
    ? cleanBase
    : `${cleanBase}/chat/completions`;

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey) {
    headers.Authorization = `Bearer ${apiKey}`;
  }

  const buildBody = (withSchema: boolean) => {
    const body: Record<string, unknown> = {
      model,
      temperature: 0,
      max_tokens: 450,
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt },
            {
              type: "image_url",
              image_url: {
                url: `data:${mimeType};base64,${base64}`,
                detail: "high",
              },
            },
          ],
        },
      ],
    };
    if (withSchema) {
      body.response_format = {
        type: "json_schema",
        json_schema: {
          name: "poker_cards",
          strict: false,
          schema: STANDARD_JSON_SCHEMA,
        },
      };
    }
    return JSON.stringify(body);
  };

  let res = await fetchFn(endpoint, {
    method: "POST",
    headers,
    signal,
    body: buildBody(true),
  });

  if (res.status === 400 || res.status === 422) {
    // Fallback for local OpenAI-compatible servers that reject json_schema
    res = await fetchFn(endpoint, {
      method: "POST",
      headers,
      signal,
      body: buildBody(false),
    });
  }

  if (!res.ok) {
    const detail = await readErrorBody(res);
    throw new Error(`OpenAI-compatible API HTTP ${res.status}${detail ? `: ${detail}` : ""}`);
  }

  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string | Array<{ text?: string }> } }>;
  };
  const content = data.choices?.[0]?.message?.content;
  const text =
    typeof content === "string"
      ? content.trim()
      : Array.isArray(content)
        ? content
            .map((part) => part.text ?? "")
            .join("")
            .trim()
        : "";

  if (!text) {
    throw new Error("OpenAI-compatible endpoint returned empty message content");
  }
  return text;
}

export async function identifyCardsWithVlm(
  req: VlmIdentifyRequest,
  opts: VlmClientOptions = {}
): Promise<VlmIdentifyResponse> {
  const env = opts.env ?? process.env;
  const fetchFn = opts.fetchFn ?? globalThis.fetch;
  const summary = getVlmConfigSummary(env);

  const provider: VlmProvider = req.provider ?? summary.defaultProvider;
  if (provider !== "gemini" && provider !== "ollama" && provider !== "openai") {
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
  const maxCards = Math.max(1, Math.min(7, req.maxCards ?? 2));
  const { mimeType, base64 } = parseImageBase64Payload(req.imageBase64);

  if (!base64) {
    throw new Error("Empty imageBase64 payload");
  }

  let apiKey = req.apiKey?.trim() || "";
  if (provider === "gemini") {
    apiKey = apiKey || env.GEMINI_API_KEY?.trim() || "";
    if (!apiKey) {
      throw new Error("Gemini API key required (set GEMINI_API_KEY or provide one in AI Settings)");
    }
  } else if (provider === "openai") {
    apiKey = apiKey || env.OPENAI_API_KEY?.trim() || "";
    if (!apiKey && !isLocalEndpoint(baseUrl)) {
      throw new Error(
        "API key required for remote OpenAI endpoint (set OPENAI_API_KEY or provide one in AI Settings)"
      );
    }
  }

  const prompt = buildPokerPrompt(maxCards, req.hint);
  const signal = buildAbortSignal(timeoutMs, opts.signal);
  const t0 = performance.now();

  let rawText: string;
  if (provider === "gemini") {
    rawText = await callGemini(fetchFn, baseUrl, model, apiKey, prompt, mimeType, base64, signal);
  } else if (provider === "ollama") {
    rawText = await callOllama(fetchFn, baseUrl, model, prompt, base64, signal);
  } else {
    rawText = await callOpenAiCompatible(
      fetchFn,
      baseUrl,
      model,
      apiKey,
      prompt,
      mimeType,
      base64,
      signal
    );
  }

  const normalized: { cards: VlmCardResult[]; notes: string } = parseAndNormalizeVlmResponse(
    rawText,
    maxCards
  );

  return {
    ok: true,
    provider,
    model,
    durationMs: Number((performance.now() - t0).toFixed(2)),
    cards: normalized.cards,
    notes: normalized.notes,
  };
}
