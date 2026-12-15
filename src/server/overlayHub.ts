import type { Response } from "express";
import {
  createDefaultOverlayConfig,
  type OverlayCard,
  type OverlayConfig,
  type OverlayControlSnapshot,
  type OverlayPosition,
  type OverlayQueueItem,
  type OverlaySeatState,
} from "../vlm/overlayTypes.js";
import { normalizeRank, normalizeSuit } from "../vlm/types.js";

export interface OverlayHubOptions {
  nowFn?: () => number;
  heartbeatMs?: number;
}

export interface SyncedCameraSeatInput {
  seatId: string;
  cameraId?: string;
  playerName?: string;
  connected: boolean;
}

export interface SeatPublishInput {
  seatId: string;
  cameraId?: string;
  playerName?: string;
  cards: OverlayCard[];
  immediate?: boolean;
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

function cloneSeat(seat: OverlaySeatState): OverlaySeatState {
  return {
    seatId: seat.seatId,
    ...(seat.cameraId ? { cameraId: seat.cameraId } : {}),
    playerName: seat.playerName,
    connected: seat.connected,
    cards: seat.cards.map((c) => ({ ...c })),
    handId: seat.handId,
    updatedAt: seat.updatedAt,
  };
}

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

  private syncedCameraOrder: string[] | null = null;
  private liveSeats = new Map<string, OverlaySeatState>();
  private displayedSeats = new Map<string, OverlaySeatState>();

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

  private orderedSeats(source: Map<string, OverlaySeatState>): OverlaySeatState[] {
    if (this.syncedCameraOrder !== null) {
      const out: OverlaySeatState[] = [];
      const seen = new Set<string>();
      for (const seatId of this.syncedCameraOrder) {
        const seat = source.get(seatId);
        if (seat && seat.connected) {
          out.push(cloneSeat(seat));
          seen.add(seatId);
        }
      }
      for (const [seatId, seat] of source.entries()) {
        if (!seen.has(seatId) && (seat.connected || seat.cards.length > 0)) {
          out.push(cloneSeat(seat));
        }
      }
      return out;
    }
    return Array.from(source.values()).map(cloneSeat);
  }

  public getSnapshot(): OverlayControlSnapshot {
    const queue = this.pending.map((p) => p.item);
    const liveSeats = this.orderedSeats(this.liveSeats);
    const displayedSeats = this.orderedSeats(this.displayedSeats);
    const hasConnectedSyncedSeat =
      this.syncedCameraOrder !== null && displayedSeats.some((s) => s.connected);
    const hasAnySeatCards = displayedSeats.some((s) => s.cards.length > 0);
    return {
      live: {
        cards: this.liveCards.map((c) => ({ ...c })),
        seats: liveSeats,
        handId: this.liveHandId,
        queuedAt: this.liveQueuedAt,
      },
      displayed: {
        cards: this.displayedCards.map((c) => ({ ...c })),
        seats: displayedSeats,
        visible:
          this.displayedCards.length > 0 ||
          hasAnySeatCards ||
          hasConnectedSyncedSeat ||
          this.config.showFoldedBacks,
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

  public syncConnectedSeats(seatsInput: SyncedCameraSeatInput[]): OverlayControlSnapshot {
    const nextOrder: string[] = [];
    const connectedSet = new Set<string>();
    const prevSig = JSON.stringify(this.orderedSeats(this.displayedSeats).map((s) => [s.seatId, s.playerName, s.connected]));

    for (const raw of seatsInput) {
      const seatId = raw.seatId.trim();
      if (!seatId) continue;
      const connected = Boolean(raw.connected);
      const playerName = (raw.playerName?.trim() || seatId).slice(0, 32);
      if (connected) {
        nextOrder.push(seatId);
        connectedSet.add(seatId);
      }

      for (const store of [this.liveSeats, this.displayedSeats]) {
        const existing = store.get(seatId);
        if (existing) {
          existing.playerName = playerName;
          existing.connected = connected;
          if (raw.cameraId) existing.cameraId = raw.cameraId;
          if (!connected) {
            existing.cards = [];
          }
        } else if (connected) {
          store.set(seatId, {
            seatId,
            ...(raw.cameraId ? { cameraId: raw.cameraId } : {}),
            playerName,
            connected: true,
            cards: [],
            handId: 0,
            updatedAt: null,
          });
        }
      }
    }

    for (const store of [this.liveSeats, this.displayedSeats]) {
      for (const [seatId, seat] of store.entries()) {
        if (!connectedSet.has(seatId)) {
          seat.connected = false;
          seat.cards = [];
          store.delete(seatId);
        }
      }
    }

    this.syncedCameraOrder = nextOrder;
    const nextSig = JSON.stringify(this.orderedSeats(this.displayedSeats).map((s) => [s.seatId, s.playerName, s.connected]));
    if (nextSig !== prevSig) {
      this.broadcastState();
    }
    return this.getSnapshot();
  }

  public publishSeatCards(input: SeatPublishInput): OverlayControlSnapshot {
    const cards = input.cards.map((c) => ({ ...c }));
    const seatId = input.seatId.trim() || "seat_01";
    const playerName = (input.playerName?.trim() || seatId).slice(0, 32);
    const now = this.nowFn();
    const handId = ++this.nextHandId;
    const immediate = Boolean(input.immediate);

    this.liveCards = cards;
    this.liveHandId = handId;
    this.liveQueuedAt = now;

    const existingLive = this.liveSeats.get(seatId);
    this.liveSeats.set(seatId, {
      seatId,
      ...(input.cameraId || existingLive?.cameraId ? { cameraId: input.cameraId ?? existingLive?.cameraId } : {}),
      playerName,
      connected: true,
      cards,
      handId,
      updatedAt: now,
    });

    if (this.syncedCameraOrder !== null && !this.syncedCameraOrder.includes(seatId)) {
      this.syncedCameraOrder.push(seatId);
    }

    if (this.liveSeats.size === 1) {
      this.config.playerName = playerName;
    }

    if (immediate || this.config.delaySec <= 0) {
      if (immediate) this.clearPendingTimers(seatId);
      this.applyDisplay("seat-cards", cards, handId, now, {
        seatId,
        cameraId: input.cameraId,
        playerName,
      });
      return this.getSnapshot();
    }

    this.enqueue("seat-cards", cards, handId, now, this.config.delaySec * 1000, {
      seatId,
      cameraId: input.cameraId,
      playerName,
    });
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

  public resetHand(immediate = false, seatId?: string): OverlayControlSnapshot {
    const now = this.nowFn();
    const handId = ++this.nextHandId;

    if (seatId) {
      const seat = this.liveSeats.get(seatId);
      if (seat) {
        seat.cards = [];
        seat.handId = handId;
        seat.updatedAt = now;
      }
      if (this.liveSeats.size <= 1) {
        this.liveCards = [];
        this.liveHandId = handId;
        this.liveQueuedAt = now;
      }
      if (immediate || this.config.delaySec <= 0) {
        if (immediate) this.clearPendingTimers(seatId);
        this.applyDisplay("reset", [], handId, now, { seatId });
        return this.getSnapshot();
      }
      this.enqueue("reset", [], handId, now, this.config.delaySec * 1000, { seatId });
      return this.getSnapshot();
    }

    this.liveCards = [];
    this.liveHandId = handId;
    this.liveQueuedAt = now;
    for (const seat of this.liveSeats.values()) {
      seat.cards = [];
      seat.handId = handId;
      seat.updatedAt = now;
    }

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
    type: "cards" | "reset" | "seat-cards",
    cards: OverlayCard[],
    handId: number,
    now: number,
    delayMs: number,
    seatMeta?: { seatId?: string; cameraId?: string; playerName?: string }
  ): void {
    const item: OverlayQueueItem = {
      id: this.nextEventId++,
      type,
      ...(seatMeta?.seatId ? { seatId: seatMeta.seatId } : {}),
      ...(seatMeta?.cameraId ? { cameraId: seatMeta.cameraId } : {}),
      ...(seatMeta?.playerName ? { playerName: seatMeta.playerName } : {}),
      cards,
      handId,
      enqueuedAt: now,
      deliverAt: now + delayMs,
    };

    const timer = setTimeout(() => {
      this.pending = this.pending.filter((p) => p.item.id !== item.id);
      this.applyDisplay(item.type, item.cards, item.handId, this.nowFn(), {
        seatId: item.seatId,
        cameraId: item.cameraId,
        playerName: item.playerName,
      });
    }, delayMs);

    this.pending.push({ item, timer });
    this.broadcastState();
  }

  private applyDisplay(
    type: "cards" | "reset" | "seat-cards",
    cards: OverlayCard[],
    handId: number,
    now: number,
    seatMeta?: { seatId?: string; cameraId?: string; playerName?: string }
  ): void {
    if (type === "seat-cards" && seatMeta?.seatId) {
      const seatId = seatMeta.seatId;
      const existing = this.displayedSeats.get(seatId);
      const playerName = (seatMeta.playerName?.trim() || existing?.playerName || seatId).slice(0, 32);
      this.displayedSeats.set(seatId, {
        seatId,
        ...(seatMeta.cameraId || existing?.cameraId ? { cameraId: seatMeta.cameraId ?? existing?.cameraId } : {}),
        playerName,
        connected: true,
        cards: cards.map((c) => ({ ...c })),
        handId,
        updatedAt: now,
      });
    } else if (type === "reset" && seatMeta?.seatId) {
      const existing = this.displayedSeats.get(seatMeta.seatId);
      if (existing) {
        existing.cards = [];
        existing.handId = handId;
        existing.updatedAt = now;
      }
    } else if (type === "reset") {
      for (const seat of this.displayedSeats.values()) {
        seat.cards = [];
        seat.handId = handId;
        seat.updatedAt = now;
      }
    }

    this.displayedCards = cards.map((c) => ({ ...c }));
    this.displayedHandId = handId;
    this.displayedUpdatedAt = now;
    this.broadcastState();
  }

  private clearPendingTimers(seatId?: string): void {
    if (seatId) {
      const keep: PendingTimerItem[] = [];
      for (const p of this.pending) {
        if (p.item.seatId === seatId) {
          clearTimeout(p.timer);
        } else {
          keep.push(p);
        }
      }
      this.pending = keep;
      return;
    }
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
