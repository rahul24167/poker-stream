import type { Rank, Suit } from "../cv/types.js";

export type OverlayPosition =
  | "bottom-left"
  | "bottom-center"
  | "bottom-right"
  | "top-left"
  | "top-right";

export interface OverlayCard {
  rank: Rank;
  suit: Suit;
  confidence: number;
}

export interface OverlaySeatState {
  seatId: string;
  cameraId?: string;
  playerName: string;
  connected: boolean;
  cards: OverlayCard[];
  handId: number;
  updatedAt: number | null;
}

export interface OverlayConfig {
  playerName: string;
  delaySec: number;
  showFoldedBacks: boolean;
  fourColor: boolean;
  position: OverlayPosition;
  scale: number;
}

export interface OverlayQueueItem {
  id: number;
  type: "cards" | "reset" | "seat-cards";
  seatId?: string;
  cameraId?: string;
  playerName?: string;
  cards: OverlayCard[];
  handId: number;
  enqueuedAt: number;
  deliverAt: number;
}

export interface OverlayPublicState {
  cards: OverlayCard[];
  seats: OverlaySeatState[];
  visible: boolean;
  updatedAt: number | null;
  handId: number;
  config: OverlayConfig;
  pendingCount: number;
  nextDeliverAt: number | null;
}

export interface OverlayControlSnapshot {
  live: {
    cards: OverlayCard[];
    seats: OverlaySeatState[];
    handId: number;
    queuedAt: number | null;
  };
  displayed: OverlayPublicState;
  queue: OverlayQueueItem[];
  clientsConnected: number;
}

export function createDefaultOverlayConfig(): OverlayConfig {
  return {
    playerName: "Hero",
    delaySec: 0,
    showFoldedBacks: false,
    fourColor: false,
    position: "bottom-left",
    scale: 1,
  };
}
