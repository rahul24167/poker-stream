import type { TrackerConfig } from "./config.js";
import type { CardPrediction, ConfirmedCard, Rank, Suit } from "./types.js";

/**
 * Stage 4: Sliding-window multi-frame consensus buffer.
 * Ensures a single noisy frame during a peel never publishes an unconfirmed card.
 */
export class MultiFrameTracker {
  private history: CardPrediction[][] = [];

  constructor(private readonly cfg: TrackerConfig) {}

  public reset(): void {
    this.history = [];
  }

  public update(predictions: CardPrediction[]): ConfirmedCard[] {
    const accepted = predictions.filter((p) => p.accepted);
    this.history.push(accepted);
    if (this.history.length > this.cfg.windowSize) {
      this.history.shift();
    }

    const counts = new Map<string, number>();
    const scores = new Map<string, number[]>();
    const latest = new Map<string, CardPrediction>();

    for (const framePreds of this.history) {
      const seenInFrame = new Set<string>();
      for (const p of framePreds) {
        if (p.rank === "?" || p.suit === "?") continue;
        const key = `${p.rank}:${p.suit}`;
        if (seenInFrame.has(key)) continue;
        seenInFrame.add(key);
        counts.set(key, (counts.get(key) ?? 0) + 1);
        const list = scores.get(key) ?? [];
        list.push(p.confidence);
        scores.set(key, list);
        latest.set(key, p);
      }
    }

    const confirmed: ConfirmedCard[] = [];
    for (const [key, hits] of counts.entries()) {
      if (hits < this.cfg.minHitsToConfirm) continue;
      const [rank, suit] = key.split(":") as [Rank, Suit];
      const scoreList = scores.get(key)!;
      const avgConfidence = scoreList.reduce((a, b) => a + b, 0) / scoreList.length;
      confirmed.push({
        rank,
        suit,
        hits,
        window: this.history.length,
        avgConfidence,
        latestPrediction: latest.get(key)!,
      });
    }

    confirmed.sort((a, b) => b.hits - a.hits || b.avgConfidence - a.avgConfidence);
    const top = confirmed.slice(0, this.cfg.maxCards);
    top.sort((a, b) => a.latestPrediction.candidate.cornerBox.x - b.latestPrediction.candidate.cornerBox.x);
    return top;
  }
}
