import type { Rank, Suit } from "../cv/types.js";

export type VlmProvider = "openai" | "anthropic" | "gemini" | "custom" | "ollama";

export interface VlmCardResult {
  rank: Rank;
  suit: Suit;
  confidence: number;
  boxNorm?: [number, number, number, number] | null;
}

export interface VlmIdentifyRequest {
  imageBase64: string;
  provider?: VlmProvider;
  model?: string;
  baseUrl?: string;
  apiKey?: string;
  maxCards?: number;
  hint?: string;
}

export interface VlmIdentifyResponse {
  ok: true;
  provider: VlmProvider;
  model: string;
  durationMs: number;
  cards: VlmCardResult[];
  notes: string;
}

export interface VlmProviderDefaults {
  defaultModel: string;
  defaultBaseUrl: string;
  requiresApiKey: boolean;
}

export interface VlmConfigSummary {
  defaultProvider: VlmProvider;
  hasGeminiKey: boolean;
  hasOpenaiKey: boolean;
  hasAnthropicKey: boolean;
  providers: Record<VlmProvider, VlmProviderDefaults>;
}

export const VLM_PROVIDER_LIST: readonly VlmProvider[] = [
  "openai",
  "anthropic",
  "gemini",
  "custom",
  "ollama",
];

const RANK_ALIASES: Record<string, Rank> = {
  A: "A",
  ACE: "A",
  "1": "A",
  "2": "2",
  "3": "3",
  "4": "4",
  "5": "5",
  "6": "6",
  "7": "7",
  "8": "8",
  "9": "9",
  "10": "10",
  T: "10",
  TEN: "10",
  J: "J",
  JACK: "J",
  Q: "Q",
  QUEEN: "Q",
  K: "K",
  KING: "K",
};

const SUIT_ALIASES: Record<string, Suit> = {
  S: "spades",
  SPADE: "spades",
  SPADES: "spades",
  "♠": "spades",
  H: "hearts",
  HEART: "hearts",
  HEARTS: "hearts",
  "♥": "hearts",
  D: "diamonds",
  DIAMOND: "diamonds",
  DIAMONDS: "diamonds",
  "♦": "diamonds",
  C: "clubs",
  CLUB: "clubs",
  CLUBS: "clubs",
  "♣": "clubs",
};

export function normalizeRank(raw: unknown): Rank | null {
  if (typeof raw !== "string" && typeof raw !== "number") return null;
  const key = String(raw).trim().toUpperCase();
  return RANK_ALIASES[key] ?? null;
}

export function normalizeSuit(raw: unknown): Suit | null {
  if (typeof raw !== "string") return null;
  const key = raw.trim().toUpperCase();
  return SUIT_ALIASES[key] ?? null;
}

function normalizeBoxNorm(raw: unknown): [number, number, number, number] | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const nums = raw.map((v) => Number(v));
  if (nums.some((n) => !Number.isFinite(n))) return null;

  // Handle models that return 0..1000 integer boxes instead of 0..1 floats
  const maxVal = Math.max(...nums);
  const scale = maxVal > 1.5 && maxVal <= 1000 ? 1000 : 1;
  const [x0, y0, x1, y1] = nums.map((n) => Math.max(0, Math.min(1, n / scale)));

  if (x1 - x0 < 0.01 || y1 - y0 < 0.01) return null;
  return [x0, y0, x1, y1];
}

function extractJsonText(rawText: string): string {
  const trimmed = rawText.trim();
  const fenceMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenceMatch?.[1]) {
    return fenceMatch[1].trim();
  }
  const firstBrace = trimmed.indexOf("{");
  const lastBrace = trimmed.lastIndexOf("}");
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    return trimmed.slice(firstBrace, lastBrace + 1);
  }
  return trimmed;
}

export function parseAndNormalizeVlmResponse(
  rawText: string,
  maxCards = 2
): { cards: VlmCardResult[]; notes: string } {
  const jsonText = extractJsonText(rawText);
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(
      `VLM returned invalid JSON: ${err instanceof Error ? err.message : String(err)}`
    );
  }

  if (!parsed || typeof parsed !== "object") {
    throw new Error("VLM response must be a JSON object");
  }

  const obj = parsed as Record<string, unknown>;
  const notes = typeof obj.notes === "string" ? obj.notes.trim() : "";
  if (obj.readableCardFaces === false) {
    return { cards: [], notes };
  }
  const rawCards = Array.isArray(obj.cards) ? obj.cards : [];

  const bestByCard = new Map<string, VlmCardResult>();
  for (const item of rawCards) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const rank = normalizeRank(rec.rank);
    const suit = normalizeSuit(rec.suit);
    if (!rank || !suit) continue;

    const confNum = Number(rec.confidence);
    const scaledConf = Number.isFinite(confNum) && confNum > 1 && confNum <= 100 ? confNum / 100 : confNum;
    const confidence = Number.isFinite(scaledConf) ? Math.max(0, Math.min(1, scaledConf)) : 0.85;
    const boxNorm = normalizeBoxNorm(rec.boxNorm);

    const key = `${rank}:${suit}`;
    const prev = bestByCard.get(key);
    if (!prev || confidence > prev.confidence) {
      bestByCard.set(key, {
        rank,
        suit,
        confidence,
        ...(boxNorm ? { boxNorm } : {}),
      });
    }
  }

  const cards = Array.from(bestByCard.values())
    .sort((a, b) => {
      if (a.boxNorm && b.boxNorm) return a.boxNorm[0] - b.boxNorm[0];
      return b.confidence - a.confidence;
    })
    .slice(0, Math.max(1, maxCards));

  return { cards, notes };
}
