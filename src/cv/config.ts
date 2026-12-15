import type { Rank, Suit } from "./types.js";

export const RANKS: readonly Rank[] = [
  "A",
  "2",
  "3",
  "4",
  "5",
  "6",
  "7",
  "8",
  "9",
  "10",
  "J",
  "Q",
  "K",
];

export const SUITS: readonly Suit[] = ["spades", "hearts", "diamonds", "clubs"];

export const RED_SUITS = new Set<Suit>(["hearts", "diamonds"]);
export const BLACK_SUITS = new Set<Suit>(["spades", "clubs"]);

export const SUIT_UNICODE: Record<Suit, string> = {
  spades: "♠",
  hearts: "♥",
  diamonds: "♦",
  clubs: "♣",
};

export interface PreprocessConfig {
  adaptiveBlockSize: number;
  adaptiveC: number;
  bgKernelSize: number;
  darkRatioThresh: number;
  minPaperBg: number;
}

export interface DetectorConfig {
  minRankH: number;
  maxRankHRatio: number;
  minRankW: number;
  maxRankWRatio: number;
  minRankArea: number;

  // Minimum local paper brightness (0..255) and ink contrast.
  // Supporting both absolute contrast and relative contrast handles dim lighting.
  paperPadPx: number;
  minPaperP85: number;
  maxPaperSat: number;
  minInkContrast: number;
  minRelInkContrast: number;

  oneMaxAspect: number;
  tenMaxGapRatio: number;
  tenMaxYDiffRatio: number;

  // White-balanced paper-normalized redness index [-1, +1].
  // Values >= redChromaClearRed are definitely red; <= redChromaClearBlack are definitely black;
  // values in between allow shape matching across all 4 suits with a color prior.
  redChromaThresh: number;
  redChromaClearRed: number;
  redChromaClearBlack: number;

  suitYStartRatio: number;
  suitYEndRatio: number;
  suitXPadRatio: number;
  minSuitHRatio: number;
  minSuitWRatio: number;
  minSuitArea: number;
  maxSuitCenterOffsetRatio: number;

  roiNorm: [number, number, number, number] | null;
}

export interface RecognizerConfig {
  rankSize: [number, number];
  suitSize: [number, number];
  minRankScore: number;
  minSuitScore: number;
  minCombinedScore: number;
  minRankMargin: number;
  minSuitMargin: number;
  aspectPenaltyWeight: number;
}

export interface TrackerConfig {
  windowSize: number;
  minHitsToConfirm: number;
  maxCards: number;
}

export interface V0Config {
  preprocess: PreprocessConfig;
  detector: DetectorConfig;
  recognizer: RecognizerConfig;
  tracker: TrackerConfig;
}

export function createDefaultConfig(): V0Config {
  return {
    preprocess: {
      adaptiveBlockSize: 35,
      adaptiveC: 11,
      bgKernelSize: 35,
      darkRatioThresh: 0.38,
      minPaperBg: 40,
    },
    detector: {
      minRankH: 18,
      maxRankHRatio: 0.35,
      minRankW: 5,
      maxRankWRatio: 0.25,
      minRankArea: 60,

      paperPadPx: 8,
      minPaperP85: 50,
      maxPaperSat: 85,
      minInkContrast: 18,
      minRelInkContrast: 0.25,

      oneMaxAspect: 0.48,
      tenMaxGapRatio: 0.45,
      tenMaxYDiffRatio: 0.25,

      redChromaThresh: 0.08,
      redChromaClearRed: 0.11,
      redChromaClearBlack: 0.04,

      suitYStartRatio: 0.88,
      suitYEndRatio: 2.15,
      suitXPadRatio: 0.04,
      minSuitHRatio: 0.35,
      minSuitWRatio: 0.3,
      minSuitArea: 100,
      maxSuitCenterOffsetRatio: 0.55,

      roiNorm: null,
    },
    recognizer: {
      rankSize: [48, 64],
      suitSize: [48, 48],
      minRankScore: 0.5,
      minSuitScore: 0.52,
      minCombinedScore: 0.54,
      minRankMargin: 0.025,
      minSuitMargin: 0.025,
      aspectPenaltyWeight: 0.2,
    },
    tracker: {
      windowSize: 5,
      minHitsToConfirm: 3,
      maxCards: 2,
    },
  };
}
