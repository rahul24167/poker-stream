/** Shared types for the pure-TypeScript Version 0 poker card CV pipeline. */

export type Rank =
  | "A"
  | "2"
  | "3"
  | "4"
  | "5"
  | "6"
  | "7"
  | "8"
  | "9"
  | "10"
  | "J"
  | "Q"
  | "K";

export type Suit = "spades" | "hearts" | "diamonds" | "clubs";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Binary 2D mask (0 = background, 255 = foreground ink). */
export interface BinaryMask {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Input RGBA frame (matching browser Canvas ImageData & decoded PNG/JPEG). */
export interface RgbaFrame {
  width: number;
  height: number;
  data: Uint8Array | Uint8ClampedArray;
}

export interface PreprocessedFrame {
  width: number;
  height: number;
  rgba: Uint8Array | Uint8ClampedArray;
  gray: Uint8Array;
  sat: Uint8Array;
  strokeMask: Uint8Array;
  paperBg: Float32Array;
  darkRatio: Float32Array;
}

export interface CardCornerCandidate {
  rankBox: Box;
  suitBox: Box;
  cornerBox: Box;
  isRed: boolean;
  rankMask: BinaryMask;
  suitMask: BinaryMask;
  tiltDeg: number;
  combinedChromaRed: number;
  rankChromaRed: number;
  suitChromaRed: number;
}

export interface CardPrediction {
  candidate: CardCornerCandidate;
  rank: Rank | "?";
  suit: Suit | "?";
  rankScore: number;
  suitScore: number;
  confidence: number;
  accepted: boolean;
  rejectReason: string | null;
}

export interface ConfirmedCard {
  rank: Rank;
  suit: Suit;
  hits: number;
  window: number;
  avgConfidence: number;
  latestPrediction: CardPrediction;
}

export interface TemplateEntry {
  label: string;
  maskNorm: Float32Array;
  aspectRatio: number;
  source: "deck" | "default";
}

export interface SerializedTemplate {
  label: string;
  width: number;
  height: number;
  /** Base64-encoded grayscale pixels (0 or 255) or plain array of 0/1 */
  pixels: number[];
  source: "deck" | "default";
}

export interface TemplatePayload {
  ranks: SerializedTemplate[];
  suits: SerializedTemplate[];
  calibratedSummary: {
    ranks: number;
    suits: number;
  };
}
