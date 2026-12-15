import type { Suit } from "../cv/types.js";
import type {
  OverlayCard,
  OverlayConfig,
  OverlayControlSnapshot,
  OverlayPosition,
  OverlayPublicState,
} from "../vlm/overlayTypes.js";
import { normalizeRank, normalizeSuit } from "../vlm/types.js";

const overlayRoot = document.getElementById("overlayRoot") as HTMLDivElement;
const seatsRow = document.getElementById("seatsRow") as HTMLDivElement;

const SUIT_SVG_PATHS: Record<Suit, string> = {
  spades:
    "M12 2C9.5 6.2 4 9.6 4 14.1C4 16.9 6.2 19 8.8 19C10.2 19 11.2 18.4 11.6 17.6C11.4 19.3 10.6 20.6 9 22H15C13.4 20.6 12.6 19.3 12.4 17.6C12.8 18.4 13.8 19 15.2 19C17.8 19 20 16.9 20 14.1C20 9.6 14.5 6.2 12 2Z",
  hearts:
    "M12 21.35L10.55 20.03C5.4 15.36 2 12.28 2 8.5C2 5.42 4.42 3 7.5 3C9.24 3 10.91 3.81 12 5.09C13.09 3.81 14.76 3 16.5 3C19.58 3 22 5.42 22 8.5C22 12.28 18.6 15.36 13.45 20.04L12 21.35Z",
  diamonds: "M12 2L20.5 12L12 22L3.5 12L12 2Z",
  clubs:
    "M12 2.5C9.7 2.5 7.9 4.3 7.9 6.6C7.9 7.8 8.4 8.9 9.2 9.6C8.7 9.4 8.1 9.3 7.5 9.3C5.1 9.3 3.2 11.2 3.2 13.6C3.2 16 5.1 17.9 7.5 17.9C9.1 17.9 10.5 17 11.2 15.7C11.1 18.1 10.3 20.1 8.8 21.5H15.2C13.7 20.1 12.9 18.1 12.8 15.7C13.5 17 14.9 17.9 16.5 17.9C18.9 17.9 20.8 16 20.8 13.6C20.8 11.2 18.9 9.3 16.5 9.3C15.9 9.3 15.3 9.4 14.8 9.6C15.6 8.9 16.1 7.8 16.1 6.6C16.1 4.3 14.3 2.5 12 2.5Z",
};

const VALID_POSITIONS = new Set<OverlayPosition>([
  "bottom-left",
  "bottom-center",
  "bottom-right",
  "top-left",
  "top-right",
]);

function makeSuitSvg(suit: Suit, className: string): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("fill", "currentColor");
  path.setAttribute("d", SUIT_SVG_PATHS[suit]);
  svg.appendChild(path);
  return svg;
}

function parseDemoCards(demoParam: string | null): OverlayCard[] | null {
  if (!demoParam) return null;
  const matches = demoParam.match(/(10|[2-9AKQJT])[shdc]/gi);
  if (!matches) return null;
  const out: OverlayCard[] = [];
  for (const token of matches.slice(0, 2)) {
    const suitChar = token.slice(-1);
    const rankPart = token.slice(0, -1);
    const rank = normalizeRank(rankPart);
    const suit = normalizeSuit(suitChar);
    if (rank && suit) {
      out.push({ rank, suit, confidence: 1 });
    }
  }
  return out.length > 0 ? out : null;
}

const params = new URLSearchParams(window.location.search);
const tableParam = params.get("table")?.trim() || "";
const obsTokenParam = params.get("obsToken")?.trim() || "";
const posParam = params.get("pos") as OverlayPosition | null;
const nameParam = params.has("name") ? params.get("name") : null;
const scaleParam = params.has("scale") ? Number(params.get("scale")) : null;
const fourColorParam = params.has("fourColor") ? params.get("fourColor") === "1" : null;
const backsParam = params.has("backs") ? params.get("backs") === "1" : null;
const demoCards = parseDemoCards(params.get("demo"));

const lastSeatHandIds = new Map<string, number>();
let lastSignature = "";

function resolveConfig(base: OverlayConfig): OverlayConfig {
  return {
    playerName: nameParam !== null ? nameParam.trim() : base.playerName,
    delaySec: base.delaySec,
    showFoldedBacks: backsParam !== null ? backsParam : base.showFoldedBacks,
    fourColor: fourColorParam !== null ? fourColorParam : base.fourColor,
    position: posParam && VALID_POSITIONS.has(posParam) ? posParam : base.position,
    scale:
      scaleParam !== null && Number.isFinite(scaleParam)
        ? Math.max(0.6, Math.min(2.0, scaleParam))
        : base.scale,
  };
}

function buildSeatPill(
  playerLabel: string,
  cards: OverlayCard[],
  cfg: OverlayConfig,
  animateReveal: boolean,
  waiting: boolean
): HTMLDivElement {
  const pill = document.createElement("div");
  pill.className = `broadcast-pill${waiting ? " waiting" : ""}`;

  if (playerLabel) {
    const header = document.createElement("div");
    header.className = "player-header";

    const dot = document.createElement("span");
    dot.className = `live-dot${waiting ? " waiting" : ""}`;

    const nameSpan = document.createElement("span");
    nameSpan.className = "player-name";
    nameSpan.textContent = playerLabel;

    header.appendChild(dot);
    header.appendChild(nameSpan);
    pill.appendChild(header);
  }

  const row = document.createElement("div");
  row.className = "cards-row";

  if (cards.length === 0) {
    for (let i = 0; i < 2; i++) {
      const back = document.createElement("div");
      back.className = "obs-card-back";
      const inner = document.createElement("div");
      inner.className = "obs-card-back-inner";
      back.appendChild(inner);
      row.appendChild(back);
    }
    pill.appendChild(row);
    return pill;
  }

  for (const card of cards) {
    const el = document.createElement("div");
    el.className = [
      "obs-card",
      `suit-${card.suit}`,
      cfg.fourColor ? "four-color" : "",
      animateReveal ? "reveal" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const corner = document.createElement("div");
    corner.className = "obs-card-corner";

    const rankEl = document.createElement("span");
    rankEl.className = `obs-card-rank${card.rank === "10" ? " is-ten" : ""}`;
    rankEl.textContent = card.rank;

    corner.appendChild(rankEl);
    corner.appendChild(makeSuitSvg(card.suit, "obs-card-mini-suit"));
    el.appendChild(corner);
    el.appendChild(makeSuitSvg(card.suit, "obs-card-center-suit"));

    row.appendChild(el);
  }

  pill.appendChild(row);
  return pill;
}

function renderOverlay(state: OverlayPublicState): void {
  const cfg = resolveConfig(state.config);
  const activeSeats =
    !demoCards && Array.isArray(state.seats) && state.seats.length > 0 ? state.seats : null;

  const sig = activeSeats
    ? JSON.stringify({
        seats: activeSeats.map((s) => ({
          id: s.seatId,
          name: s.playerName,
          connected: s.connected,
          cards: s.cards.map((c) => `${c.rank}:${c.suit}`),
          handId: s.handId,
        })),
        visible: state.visible,
        cfg,
      })
    : JSON.stringify({
        cards: (demoCards ?? state.cards).map((c) => `${c.rank}:${c.suit}`),
        visible: demoCards ? true : state.cards.length > 0 || cfg.showFoldedBacks,
        handId: state.handId,
        cfg,
      });

  if (sig === lastSignature) return;
  lastSignature = sig;

  overlayRoot.className = `overlay-stage pos-${cfg.position}`;
  overlayRoot.style.setProperty("--obs-scale", String(cfg.scale));

  if (activeSeats) {
    const visible = state.visible || activeSeats.some((s) => s.cards.length > 0 || s.connected);
    seatsRow.classList.toggle("is-hidden", !visible);
    if (!visible) return;

    seatsRow.innerHTML = "";
    const activeIds = new Set<string>();
    for (const seat of activeSeats) {
      activeIds.add(seat.seatId);
      const prevHand = lastSeatHandIds.get(seat.seatId) ?? -1;
      const animateReveal = seat.cards.length > 0 && seat.handId !== prevHand;
      lastSeatHandIds.set(seat.seatId, seat.handId);
      seatsRow.appendChild(
        buildSeatPill(seat.playerName, seat.cards, cfg, animateReveal, seat.cards.length === 0)
      );
    }
    for (const oldId of Array.from(lastSeatHandIds.keys())) {
      if (!activeIds.has(oldId)) lastSeatHandIds.delete(oldId);
    }
    return;
  }

  const cards = demoCards ?? state.cards;
  const visible = demoCards ? true : cards.length > 0 || cfg.showFoldedBacks;
  seatsRow.classList.toggle("is-hidden", !visible);
  if (!visible) {
    lastSeatHandIds.set("__single__", state.handId);
    return;
  }

  const animateReveal = state.handId !== (lastSeatHandIds.get("__single__") ?? -1);
  lastSeatHandIds.set("__single__", state.handId);
  seatsRow.innerHTML = "";
  seatsRow.appendChild(buildSeatPill(cfg.playerName, cards, cfg, animateReveal, cards.length === 0));
}

function buildTableQuery(extra?: string): string {
  const sp = new URLSearchParams();
  if (extra) {
    const [k, v] = extra.split("=");
    if (k && v) sp.set(k, v);
  }
  if (tableParam) {
    sp.set("table", tableParam);
  }
  if (obsTokenParam) {
    sp.set("obsToken", obsTokenParam);
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : "";
}

function connectOverlayStream(): void {
  const es = new EventSource(`/api/overlay/stream${buildTableQuery()}`);
  es.addEventListener("state", (ev) => {
    try {
      const snap = JSON.parse((ev as MessageEvent<string>).data) as OverlayControlSnapshot;
      renderOverlay(snap.displayed);
    } catch {
      // Ignore malformed SSE payload
    }
  });
  es.onerror = () => {
    es.close();
    window.setTimeout(connectOverlayStream, 2000);
  };
}

async function boot(): Promise<void> {
  if (demoCards) {
    renderOverlay({
      cards: demoCards,
      seats: [],
      visible: true,
      updatedAt: Date.now(),
      handId: 1,
      config: {
        playerName: "Hero",
        delaySec: 0,
        showFoldedBacks: false,
        fourColor: false,
        position: "bottom-left",
        scale: 1,
      },
      pendingCount: 0,
      nextDeliverAt: null,
    });
    return;
  }

  try {
    const res = await fetch(`/api/overlay/state${buildTableQuery()}`);
    if (res.ok) {
      const snap = (await res.json()) as OverlayControlSnapshot;
      renderOverlay(snap.displayed);
    }
  } catch {
    // connectOverlayStream handles reconnects automatically
  }

  connectOverlayStream();
}

void boot();
