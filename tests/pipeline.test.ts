import path from "node:path";
import { describe, expect, it } from "vitest";
import { createDefaultConfig } from "../src/cv/config.js";
import { analyzeFrame } from "../src/cv/pipeline.js";
import { CardRecognizer } from "../src/cv/recognizer.js";
import { TemplateLibrary } from "../src/cv/templates.js";
import { MultiFrameTracker } from "../src/cv/tracker.js";
import type { RgbaFrame, Suit } from "../src/cv/types.js";
import { DiskTemplateStore, parseCardCode } from "../src/server/templateStore.js";

function loadDefaultLibrary() {
  const cfg = createDefaultConfig();
  const store = new DiskTemplateStore(path.join(process.cwd(), "templates"));
  return {
    cfg,
    library: new TemplateLibrary(cfg.recognizer, store.loadPayload()),
  };
}

function makeSyntheticPeelFrame(
  cards: Array<{ rank: string; suit: Suit; x: number; y: number }>,
  tiltDeg = 0
): RgbaFrame {
  const width = 1024;
  const height = 576;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = 52;
    data[i * 4 + 1] = 48;
    data[i * 4 + 2] = 42;
    data[i * 4 + 3] = 255;
  }

  const store = new DiskTemplateStore(path.join(process.cwd(), "templates"));
  const payload = store.loadPayload();

  for (const card of cards) {
    const rankTplName = card.rank === "10" ? "10" : card.rank;
    const rankEntries = payload.ranks.filter((t) => t.label === rankTplName && t.source === "default");
    const rankTpl = card.rank === "10" && rankEntries.length > 1 ? rankEntries[1] : rankEntries[0];
    const suitTpl = payload.suits.find((t) => t.label === card.suit && t.source === "default")!;

    const cardW = 190;
    const cardH = 270;
    const cardRgba = new Uint8ClampedArray(cardW * cardH * 4);
    for (let y = 0; y < cardH; y++) {
      for (let x = 0; x < cardW; x++) {
        const p = (y * cardW + x) * 4;
        const border = x < 2 || x >= cardW - 2 || y < 2 || y >= cardH - 2;
        cardRgba[p] = border ? 90 : 182;
        cardRgba[p + 1] = border ? 90 : 178;
        cardRgba[p + 2] = border ? 90 : 170;
        cardRgba[p + 3] = 255;
      }
    }

    const isRed = card.suit === "hearts" || card.suit === "diamonds";
    const ink: [number, number, number] = isRed ? [140, 22, 28] : [20, 22, 26];

    const stamp = (
      tpl: { width: number; height: number; pixels: number[] },
      ox: number,
      oy: number,
      dstW: number,
      dstH: number
    ) => {
      for (let dy = 0; dy < dstH; dy++) {
        const sy = Math.floor((dy * tpl.height) / dstH);
        for (let dx = 0; dx < dstW; dx++) {
          const sx = Math.floor((dx * tpl.width) / dstW);
          if (tpl.pixels[sy * tpl.width + sx] > 0) {
            const p = ((oy + dy) * cardW + (ox + dx)) * 4;
            cardRgba[p] = ink[0];
            cardRgba[p + 1] = ink[1];
            cardRgba[p + 2] = ink[2];
          }
        }
      }
    };

    const rH = 58;
    const rW = Math.max(12, Math.round((rH * rankTpl.width) / rankTpl.height));
    const sH = 48;
    const sW = Math.max(16, Math.round((sH * suitTpl.width) / suitTpl.height));
    stamp(rankTpl, 14, 16, rW, rH);
    stamp(suitTpl, 14 + Math.max(0, Math.round((rW - sW) / 2)), 82, sW, sH);

    const rad = (tiltDeg * Math.PI) / 180;
    const cos = Math.cos(rad);
    const sin = Math.sin(rad);
    const cx = cardW / 2;
    const cy = cardH / 2;

    for (let dy = -30; dy < cardH + 30; dy++) {
      for (let dx = -30; dx < cardW + 30; dx++) {
        const sx = Math.round(cos * (dx - cx) + sin * (dy - cy) + cx);
        const sy = Math.round(-sin * (dx - cx) + cos * (dy - cy) + cy);
        if (sx < 0 || sx >= cardW || sy < 0 || sy >= cardH) continue;
        const fx = card.x + dx;
        const fy = card.y + dy;
        if (fx < 0 || fx >= width || fy < 0 || fy >= height) continue;
        const sp = (sy * cardW + sx) * 4;
        const dp = (fy * width + fx) * 4;
        data[dp] = cardRgba[sp];
        data[dp + 1] = cardRgba[sp + 1];
        data[dp + 2] = cardRgba[sp + 2];
      }
    }
  }

  return { width, height, data };
}

describe("TypeScript V0 CV Pipeline", () => {
  it("parses shorthand card codes", () => {
    expect(parseCardCode("Qh")).toEqual({ rank: "Q", suit: "hearts" });
    expect(parseCardCode("10s")).toEqual({ rank: "10", suit: "spades" });
    expect(parseCardCode("ad")).toEqual({ rank: "A", suit: "diamonds" });
    expect(parseCardCode("2C")).toEqual({ rank: "2", suit: "clubs" });
  });

  it("detects overlapping synthetic hole cards", () => {
    const { cfg, library } = loadDefaultLibrary();
    const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
    const frame = makeSyntheticPeelFrame([
      { rank: "Q", suit: "hearts", x: 360, y: 120 },
      { rank: "10", suit: "spades", x: 460, y: 130 },
    ]);

    const res = analyzeFrame(frame, cfg, recognizer);
    const accepted = res.predictions.filter((p) => p.accepted).map((p) => `${p.rank}:${p.suit}`);
    expect(accepted).toContain("Q:hearts");
    expect(accepted).toContain("10:spades");
  });

  it("keeps red cards red under dim lighting and cool blue shadow tint", () => {
    const { cfg, library } = loadDefaultLibrary();
    const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
    const base = makeSyntheticPeelFrame([
      { rank: "Q", suit: "hearts", x: 360, y: 120 },
      { rank: "A", suit: "diamonds", x: 520, y: 120 },
    ]);

    // Scale down brightness by 45% and add cool blue ambient tint (B > G > R)
    const tinted = new Uint8ClampedArray(base.data.length);
    for (let i = 0; i < base.width * base.height; i++) {
      const p = i * 4;
      tinted[p] = Math.round(base.data[p] * 0.42);
      tinted[p + 1] = Math.round(base.data[p + 1] * 0.48);
      tinted[p + 2] = Math.round(base.data[p + 2] * 0.56);
      tinted[p + 3] = 255;
    }

    const res = analyzeFrame({ width: base.width, height: base.height, data: tinted }, cfg, recognizer);
    const accepted = res.predictions.filter((p) => p.accepted);
    expect(accepted.map((p) => `${p.rank}:${p.suit}`)).toContain("Q:hearts");
    expect(accepted.map((p) => `${p.rank}:${p.suit}`)).toContain("A:diamonds");
    for (const p of accepted) {
      expect(p.candidate.isRed).toBe(true);
    }
  });

  it("detects tilted cards via Rank->Suit deskewing", () => {
    const { cfg, library } = loadDefaultLibrary();
    const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
    const frame = makeSyntheticPeelFrame(
      [
        { rank: "A", suit: "diamonds", x: 310, y: 130 },
        { rank: "K", suit: "clubs", x: 520, y: 130 },
      ],
      -12
    );

    const res = analyzeFrame(frame, cfg, recognizer);
    const accepted = res.predictions.filter((p) => p.accepted).map((p) => `${p.rank}:${p.suit}`);
    expect(accepted).toContain("A:diamonds");
    expect(accepted).toContain("K:clubs");
  });

  it("confirms cards only after minHitsToConfirm frames", () => {
    const { cfg, library } = loadDefaultLibrary();
    const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
    const frame = makeSyntheticPeelFrame([{ rank: "8", suit: "hearts", x: 400, y: 130 }]);
    const preds = analyzeFrame(frame, cfg, recognizer).predictions;

    const tracker = new MultiFrameTracker(cfg.tracker);
    expect(tracker.update(preds)).toHaveLength(0);
    expect(tracker.update(preds)).toHaveLength(0);
    const confirmed = tracker.update(preds);
    expect(confirmed).toHaveLength(1);
    expect(confirmed[0].rank).toBe("8");
    expect(confirmed[0].suit).toBe("hearts");

    tracker.reset();
    expect(tracker.update([])).toHaveLength(0);
  });
});
