import type { Response } from "express";
import {
  createDefaultOverlayConfig,
  type OverlayCard,
  type OverlayConfig,
  type OverlayControlSnapshot,
  type OverlayPosition,
  type OverlayQueueItem,
} from "../vlm/overlayTypes.js";
import { normalizeRank, normalizeSuit } from "../vlm/types.js";

export interface OverlayHubOptions {
  nowFn?: () => number;
  heartbeatMs?: number;
}

interface PendingTimerItem {
  item: OverlayQueueItem;
  timer: ReturnType<typeof setTimeout>;
}

const VALID_POSITIONS = new Set<OverlayPosition>([
  "bottom-left",
  "bottom-center",
  "bottom-right",
  "top-left",
  "top-right",
]);

export function sanitizeOverlayCards(raw: unknown, maxCards = 2): OverlayCard[] {
  if (!Array.isArray(raw)) return [];
  const best = new Map<string, OverlayCard>();
  for (const entry of raw) {
    if (!entry || typeof entry !== "object") continue;
    const rec = entry as Record<string, unknown>;
    const rank = normalizeRank(rec.rank);
    const suit = normalizeSuit(rec.suit);
    if (!rank || !suit) continue;
    const conf = Number(rec.confidence);
    const confidence = Number.isFinite(conf) ? Math.max(0, Math.min(1, conf)) : 0.9;
    const key = `${rank}:${suit}`;
    const prev = best.get(key);
    if (!prev || confidence > prev.confidence) {
      best.set(key, { rank, suit, confidence });
    }
  }
  return Array.from(best.values()).slice(0, Math.max(1, maxCards));
}

export class OverlayHub {
  private readonly nowFn: () => number;
  private readonly heartbeatMs: number;
  private config: OverlayConfig = createDefaultOverlayConfig();

  private nextHandId = 0;
  private nextEventId = 1;

  private liveCards: OverlayCard[] = [];
  private liveHandId = 0;
  private liveQueuedAt: number | null = null;

  private displayedCards: OverlayCard[] = [];
  private displayedHandId = 0;
  private displayedUpdatedAt: number | null = null;

  private pending: PendingTimerItem[] = [];
  private clients = new Map<Response, "obs" | "control">();
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;

  constructor(options: OverlayHubOptions = {}) {
    this.nowFn = options.nowFn ?? (() => Date.now());
    this.heartbeatMs = options.heartbeatMs ?? 20_000;
  }

  private countObsClients(): number {
    let n = 0;
    for (const role of this.clients.values()) {
      if (role === "obs") n++;
    }
    return n;
  }

  public getSnapshot(): OverlayControlSnapshot {
    const queue = this.pending.map((p) => p.item);
    return {
      live: {
        cards: this.liveCards.map((c) => ({ ...c })),
        handId: this.liveHandId,
        queuedAt: this.liveQueuedAt,
      },
      displayed: {
        cards: this.displayedCards.map((c) => ({ ...c })),
        visible: this.displayedCards.length > 0 || this.config.showFoldedBacks,
        updatedAt: this.displayedUpdatedAt,
        handId: this.displayedHandId,
        config: { ...this.config },
        pendingCount: queue.length,
        nextDeliverAt: queue.length > 0 ? queue[0].deliverAt : null,
      },
      queue,
      clientsConnected: this.countObsClients(),
    };
  }

  public updateConfig(patch: Partial<OverlayConfig>): OverlayControlSnapshot {
    if (typeof patch.playerName === "string") {
      this.config.playerName = patch.playerName.trim().slice(0, 32);
    }
    if (patch.delaySec !== undefined) {
      const delay = Number(patch.delaySec);
      if (Number.isFinite(delay)) {
        this.config.delaySec = Math.max(0, Math.min(600, Math.round(delay)));
      }
    }
    if (typeof patch.showFoldedBacks === "boolean") {
      this.config.showFoldedBacks = patch.showFoldedBacks;
    }
    if (typeof patch.fourColor === "boolean") {
      this.config.fourColor = patch.fourColor;
    }
    if (patch.position && VALID_POSITIONS.has(patch.position)) {
      this.config.position = patch.position;
    }
    if (patch.scale !== undefined) {
      const sc = Number(patch.scale);
      if (Number.isFinite(sc)) {
        this.config.scale = Math.max(0.6, Math.min(2.0, Number(sc.toFixed(2))));
      }
    }

    this.broadcastState();
    return this.getSnapshot();
  }

  public publishCards(cardsInput: OverlayCard[], immediate = false): OverlayControlSnapshot {
    const cards = cardsInput.map((c) => ({ ...c }));
    const now = this.nowFn();
    const handId = ++this.nextHandId;
    this.liveCards = cards;
    this.liveHandId = handId;
    this.liveQueuedAt = now;

    if (immediate || this.config.delaySec <= 0) {
      if (immediate) this.clearPendingTimers();
      this.applyDisplay("cards", cards, handId, now);
      return this.getSnapshot();
    }

    this.enqueue("cards", cards, handId, now, this.config.delaySec * 1000);
    return this.getSnapshot();
  }

  public resetHand(immediate = false): OverlayControlSnapshot {
    const now = this.nowFn();
    const handId = ++this.nextHandId;
    this.liveCards = [];
    this.liveHandId = handId;
    this.liveQueuedAt = now;

    if (immediate || this.config.delaySec <= 0) {
      if (immediate) this.clearPendingTimers();
      this.applyDisplay("reset", [], handId, now);
      return this.getSnapshot();
    }

    this.enqueue("reset", [], handId, now, this.config.delaySec * 1000);
    return this.getSnapshot();
  }

  public addSseClient(res: Response, role: "obs" | "control" = "obs"): () => void {
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");
    res.setHeader("X-Accel-Buffering", "no");
    res.flushHeaders?.();

    this.clients.set(res, role);
    this.ensureHeartbeat();
    const snap = this.getSnapshot();
    this.writeSseEvent(res, "state", snap);
    if (role === "obs") {
      this.broadcastToOthers(res, "state", snap);
    }

    let removed = false;
    return () => {
      if (removed) return;
      removed = true;
      const prevRole = this.clients.get(res);
      this.clients.delete(res);
      if (this.clients.size === 0 && this.heartbeatTimer) {
        clearInterval(this.heartbeatTimer);
        this.heartbeatTimer = null;
      } else if (prevRole === "obs") {
        this.broadcastState();
      }
    };
  }

  public dispose(): void {
    this.clearPendingTimers();
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    for (const res of this.clients.keys()) {
      try {
        res.end();
      } catch {
        // Ignore already-closed responses
      }
    }
    this.clients.clear();
  }

  private enqueue(
    type: "cards" | "reset",
    cards: OverlayCard[],
    handId: number,
    now: number,
    delayMs: number
  ): void {
    const item: OverlayQueueItem = {
      id: this.nextEventId++,
      type,
      cards,
      handId,
      enqueuedAt: now,
      deliverAt: now + delayMs,
    };

    const timer = setTimeout(() => {
      this.pending = this.pending.filter((p) => p.item.id !== item.id);
      this.applyDisplay(item.type, item.cards, item.handId, this.nowFn());
    }, delayMs);

    this.pending.push({ item, timer });
    this.broadcastState();
  }

  private applyDisplay(
    _type: "cards" | "reset",
    cards: OverlayCard[],
    handId: number,
    now: number
  ): void {
    this.displayedCards = cards.map((c) => ({ ...c }));
    this.displayedHandId = handId;
    this.displayedUpdatedAt = now;
    this.broadcastState();
  }

  private clearPendingTimers(): void {
    for (const p of this.pending) {
      clearTimeout(p.timer);
    }
    this.pending = [];
  }

  private ensureHeartbeat(): void {
    if (this.heartbeatTimer || this.heartbeatMs <= 0) return;
    this.heartbeatTimer = setInterval(() => {
      for (const res of this.clients.keys()) {
        try {
          res.write(": ping\n\n");
        } catch {
          this.clients.delete(res);
        }
      }
    }, this.heartbeatMs);
    this.heartbeatTimer.unref?.();
  }

  private writeSseEvent(res: Response, event: string, data: unknown): void {
    try {
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    } catch {
      this.clients.delete(res);
    }
  }

  private broadcastToOthers(skip: Response, event: string, data: unknown): void {
    for (const res of this.clients.keys()) {
      if (res !== skip) {
        this.writeSseEvent(res, event, data);
      }
    }
  }

  private broadcastState(): void {
    if (this.clients.size === 0) return;
    const snap = this.getSnapshot();
    for (const res of this.clients.keys()) {
      this.writeSseEvent(res, "state", snap);
    }
  }
}
