import {
  parseAndNormalizeVlmResponse,
  type VlmCardResult,
  type VlmIdentifyRequest,
  type VlmIdentifyResponse,
  type VlmProvider,
} from "./types.js";

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface CoreVlmCallOptions {
  fetchFn?: FetchLike;
  timeoutMs?: number;
  signal?: AbortSignal;
  defaultModel?: string;
  defaultBaseUrl?: string;
}

export const DEFAULT_CLOUD_TIMEOUT_MS = 30_000;
export const DEFAULT_LOCAL_TIMEOUT_MS = 180_000;

export function trimTrailingSlashes(url: string): string {
  return url.replace(/\/+$/, "");
}

export function isLocalEndpoint(url: string): boolean {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return host === "localhost" || host === "127.0.0.1" || host === "0.0.0.0" || host === "::1";
  } catch {
    return false;
  }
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
  let mimeType = "image/jpeg";
  try {
    const bin = atob(clean.slice(0, 24));
    if (
      bin.length >= 4 &&
      bin.charCodeAt(0) === 0x89 &&
      bin.charCodeAt(1) === 0x50 &&
      bin.charCodeAt(2) === 0x4e
    ) {
      mimeType = "image/png";
    } else if (bin.length >= 12 && bin.slice(0, 4) === "RIFF" && bin.slice(8, 12) === "WEBP") {
      mimeType = "image/webp";
    }
  } catch {
    // Fallback to image/jpeg when header inspection fails
  }
  return { mimeType, base64: clean };
}

export function buildPokerPrompt(maxCards: number, hint?: string): string {
  const lines = [
    `Inspect this poker peel-zone crop and identify up to ${maxCards} face-up playing cards.`,
    maxCards >= 2
      ? "A player normally peels TWO overlapping or fanned hole cards (one partially behind or beside the other, often with one corner dimmer or closer to fingers). Carefully scan the ENTIRE crop for BOTH card corners—do NOT stop after reading only the first or brightest card."
      : "Carefully scan the crop for a legible playing-card corner.",
    '1. In "notes": briefly describe what is actually visible (empty felt, wall, hands/card backs only, OR describe EVERY visible card corner from left to right with ink color, rank, and suit—explicitly checking behind/beside the front card for a second fanned card).',
    '2. Set "readableCardFaces" to true if at least one playing-card corner (rank and suit pip) is legible; false ONLY if no printed card face is readable (empty felt, wall, hands, or face-down backs only).',
    '3. Populate "cards" from left to right matching EVERY legible card described in "notes":',
    '- If "readableCardFaces" is false, "cards" MUST be []. Never invent unseen cards.',
    `- If ${maxCards >= 2 ? "two" : "multiple"} fanned or overlapping cards are visible, include ALL legible cards (up to ${maxCards}) even if the underneath card is partially shadowed or near a finger edge.`,
    "- clubs = black three-lobed clover; spades = black pointed leaf with stem; diamonds = red diamond polygon; hearts = red heart with rounded top lobes.",
    "- Distinguish carefully between similar ranks (10 has two digits '1'+'0', face cards J/Q/K, 6 vs 9, 3 vs 8).",
    "- confidence must be between 0.0 and 1.0.",
    "- boxNorm (optional): [x0, y0, x1, y1] normalized 0.0..1.0 around each card corner, or null.",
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

export function buildAbortSignal(timeoutMs: number, externalSignal?: AbortSignal): AbortSignal {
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
        options: { temperature: 0, num_ctx: 2048, num_predict: 160 },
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

async function callAnthropic(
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
  const endpoint = cleanBase.endsWith("/v1/messages")
    ? cleanBase
    : cleanBase.endsWith("/v1")
      ? `${cleanBase}/messages`
      : `${cleanBase}/v1/messages`;

  const normalizedMime = mimeType === "image/jpg" ? "image/jpeg" : mimeType;

  const res = await fetchFn(endpoint, {
    method: "POST",
    signal,
    headers: {
      "Content-Type": "application/json",
      "x-api-key": apiKey,
      "anthropic-version": "2023-06-01",
      "anthropic-dangerous-direct-browser-access": "true",
    },
    body: JSON.stringify({
      model,
      max_tokens: 450,
      temperature: 0,
      system:
        "You are an exact poker playing-card vision reader. Respond strictly with valid JSON matching the requested schema.",
      messages: [
        {
          role: "user",
          content: [
            {
              type: "image",
              source: {
                type: "base64",
                media_type: normalizedMime,
                data: base64,
              },
            },
            {
              type: "text",
              text: `${prompt}\n\nRespond ONLY with a single JSON object (no markdown fences) matching {"notes":"brief observation","readableCardFaces":true,"cards":[{"rank":"A|K|Q|J|10|9|8|7|6|5|4|3|2","suit":"spades|hearts|diamonds|clubs","confidence":0.95}]}.`,
            },
          ],
        },
      ],
    }),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`Anthropic HTTP ${res.status}: ${errText.slice(0, 300)}`);
  }

  const json = (await res.json()) as {
    content?: Array<{ type?: string; text?: string }>;
    error?: { message?: string };
  };
  if (json.error?.message) {
    throw new Error(`Anthropic API error: ${json.error.message}`);
  }
  const rawText =
    json.content
      ?.filter((block) => block.type === "text" && typeof block.text === "string")
      .map((block) => block.text ?? "")
      .join("\n")
      .trim() ?? "";

  if (!rawText) {
    throw new Error("Anthropic returned an empty response payload");
  }
  return rawText;
}

export async function executeDirectVlmIdentify(
  req: VlmIdentifyRequest & { provider: VlmProvider; model: string; baseUrl: string },
  opts: CoreVlmCallOptions = {}
): Promise<VlmIdentifyResponse> {
  const fetchFn = opts.fetchFn ?? globalThis.fetch;
  const provider = req.provider;
  const model = req.model.trim();
  const baseUrl = trimTrailingSlashes(req.baseUrl.trim());
  const defaultTimeout =
    provider === "ollama" || isLocalEndpoint(baseUrl)
      ? DEFAULT_LOCAL_TIMEOUT_MS
      : DEFAULT_CLOUD_TIMEOUT_MS;
  const timeoutMs = opts.timeoutMs ?? defaultTimeout;
  const maxCards = Math.max(1, Math.min(7, req.maxCards ?? 2));
  const { mimeType, base64 } = parseImageBase64Payload(req.imageBase64);

  if (!base64) {
    throw new Error("Empty imageBase64 payload");
  }

  const apiKey = req.apiKey?.trim() || "";
  if (provider === "gemini" && !apiKey) {
    throw new Error("Gemini API key required (enter your API key in AI Settings)");
  }
  if (provider === "anthropic" && !apiKey) {
    throw new Error("Anthropic API key required (enter your API key in AI Settings)");
  }
  if ((provider === "openai" || provider === "custom") && !apiKey && !isLocalEndpoint(baseUrl)) {
    throw new Error("API key required for remote AI provider endpoint");
  }

  const prompt = buildPokerPrompt(maxCards, req.hint);
  const signal = buildAbortSignal(timeoutMs, opts.signal);
  const t0 = performance.now();

  let rawText: string;
  if (provider === "gemini") {
    rawText = await callGemini(fetchFn, baseUrl, model, apiKey, prompt, mimeType, base64, signal);
  } else if (provider === "anthropic") {
    rawText = await callAnthropic(fetchFn, baseUrl, model, apiKey, prompt, mimeType, base64, signal);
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
