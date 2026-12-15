import { BLACK_SUITS, RED_SUITS, type DetectorConfig, type RecognizerConfig } from "./config.js";
import { TemplateLibrary, normalizeGlyph } from "./templates.js";
import type {
  BinaryMask,
  CardCornerCandidate,
  CardPrediction,
  Rank,
  Suit,
  TemplateEntry,
} from "./types.js";

/** Normalized cross-correlation (equivalent to OpenCV TM_CCOEFF_NORMED). */
function ncc(a: Float32Array, b: Float32Array): number {
  const n = a.length;
  let sumA = 0;
  let sumB = 0;
  for (let i = 0; i < n; i++) {
    sumA += a[i];
    sumB += b[i];
  }
  const meanA = sumA / n;
  const meanB = sumB / n;

  let num = 0;
  let varA = 0;
  let varB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    varA += da * da;
    varB += db * db;
  }

  const denom = Math.sqrt(varA * varB);
  return denom > 1e-9 ? num / denom : 0;
}

function matchAgainstLibrary(
  glyphMask: BinaryMask,
  targetSize: [number, number],
  candidates: Map<string, TemplateEntry[]>,
  allowedLabels: Set<Suit> | null,
  aspectWeight: number
): { label: string; score: number; margin: number } {
  const { maskNorm: obsNorm, aspectRatio: obsAspect } = normalizeGlyph(glyphMask, targetSize);

  let bestLabel = "?";
  let bestScore = -1;
  let secondBest = 0;

  for (const [label, entries] of candidates.entries()) {
    if (allowedLabels !== null && !allowedLabels.has(label as Suit)) continue;
    let labelBest = 0;
    for (const entry of entries) {
      const corr = Math.max(0, ncc(obsNorm, entry.maskNorm));
      const ratioDiff = Math.abs(
        Math.log(Math.max(obsAspect, 0.05) / Math.max(entry.aspectRatio, 0.05))
      );
      const score = corr * Math.exp(-aspectWeight * ratioDiff);
      if (score > labelBest) labelBest = score;
    }
    if (labelBest > bestScore) {
      if (bestScore > secondBest) secondBest = bestScore;
      bestScore = labelBest;
      bestLabel = label;
    } else if (labelBest > secondBest) {
      secondBest = labelBest;
    }
  }

  const clampedBest = Math.max(0, bestScore);
  return {
    label: bestLabel,
    score: clampedBest,
    margin: Math.max(0, clampedBest - secondBest),
  };
}

/** Stage 3: Recognize Rank & Suit with soft/hard color gating and confidence thresholds. */
export class CardRecognizer {
  constructor(
    private readonly cfg: RecognizerConfig,
    public readonly library: TemplateLibrary,
    private readonly detCfg?: DetectorConfig
  ) {}

  public recognize(candidate: CardCornerCandidate): CardPrediction {
    const rankMatch = matchAgainstLibrary(
      candidate.rankMask,
      this.cfg.rankSize,
      this.library.ranks,
      null,
      this.cfg.aspectPenaltyWeight
    );

    const clearRed = this.detCfg?.redChromaClearRed ?? 0.11;
    const clearBlack = this.detCfg?.redChromaClearBlack ?? 0.04;
    const ch = candidate.combinedChromaRed;

    let allowedSuits: Set<Suit> | null = null;
    if (ch >= clearRed) {
      allowedSuits = RED_SUITS;
    } else if (ch <= clearBlack) {
      allowedSuits = BLACK_SUITS;
    }

    const suitMatch = matchAgainstLibrary(
      candidate.suitMask,
      this.cfg.suitSize,
      this.library.suits,
      allowedSuits,
      this.cfg.aspectPenaltyWeight
    );

    const confidence = 0.5 * (rankMatch.score + suitMatch.score);
    const minPair = Math.min(rankMatch.score, suitMatch.score);

    let rejectReason: string | null = null;
    if (rankMatch.score < this.cfg.minRankScore) {
      rejectReason = `low_rank_score(${rankMatch.score.toFixed(2)})`;
    } else if (suitMatch.score < this.cfg.minSuitScore) {
      rejectReason = `low_suit_score(${suitMatch.score.toFixed(2)})`;
    } else if (rankMatch.margin < this.cfg.minRankMargin) {
      rejectReason = `ambiguous_rank(margin=${rankMatch.margin.toFixed(2)})`;
    } else if (suitMatch.margin < this.cfg.minSuitMargin) {
      rejectReason = `ambiguous_suit(margin=${suitMatch.margin.toFixed(2)})`;
    } else if (confidence < this.cfg.minCombinedScore || minPair < 0.45) {
      rejectReason = `low_confidence(${confidence.toFixed(2)})`;
    }

    return {
      candidate,
      rank: rankMatch.label as Rank | "?",
      suit: suitMatch.label as Suit | "?",
      rankScore: rankMatch.score,
      suitScore: suitMatch.score,
      confidence,
      accepted: rejectReason === null,
      rejectReason,
    };
  }

  public recognizeAll(candidates: CardCornerCandidate[]): CardPrediction[] {
    const preds = candidates.map((c) => this.recognize(c));
    const accepted = preds
      .filter((p) => p.accepted)
      .sort((a, b) => b.confidence - a.confidence);

    const deduped: CardPrediction[] = [];
    const seen = new Set<string>();
    for (const p of accepted) {
      const key = `${p.rank}:${p.suit}`;
      if (seen.has(key)) continue;
      seen.add(key);
      deduped.push(p);
    }

    deduped.sort((a, b) => a.candidate.cornerBox.x - b.candidate.cornerBox.x);
    const rejected = preds.filter((p) => !p.accepted);
    return [...deduped, ...rejected];
  }
}
