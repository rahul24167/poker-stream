import { describe, expect, it } from "vitest";
import type { CardPrediction } from "../src/cv/types.js";
import { identifyCardsWithVlm, parseImageBase64Payload } from "../src/server/vlmClient.js";
import { executeDirectVlmIdentify } from "../src/vlm/clientCore.js";
import { validateByokKeyFormat } from "../src/client/directRecognition.js";
import { CardCornerGate, evaluateCvPredictions } from "../src/vlm/cardGate.js";
import { RollingFrameBuffer } from "../src/vlm/frameBuffer.js";
import {
  assessBrowserCropQuality,
  enhanceLowLightRgbaInPlace,
} from "../src/vlm/frameQuality.js";
import { PeelMotionDetector, computeRoiRect } from "../src/vlm/motion.js";
import { parseAndNormalizeVlmResponse } from "../src/vlm/types.js";

function makeSolidFrame(
  width: number,
  height: number,
  bgLuma: number,
  patch?: { x0: number; y0: number; x1: number; y1: number; luma: number }
) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const inPatch =
        patch && x >= patch.x0 && x < patch.x1 && y >= patch.y0 && y < patch.y1;
      const v = inPatch ? patch!.luma : bgLuma;
      const p = (y * width + x) * 4;
      data[p] = v;
      data[p + 1] = v;
      data[p + 2] = v;
      data[p + 3] = 255;
    }
  }
  return { width, height, data };
}

describe("VLM Response Normalization", () => {
  it("normalizes aliases, fenced JSON, 0..1000 boxes, and deduplicates cards", () => {
    const raw = [
      "```json",
      JSON.stringify({
        cards: [
          { rank: "ace", suit: "♠", confidence: 0.91, boxNorm: [500, 200, 800, 700] },
          { rank: "t", suit: "H", confidence: 0.88, boxNorm: [100, 200, 400, 700] },
          { rank: "10", suit: "hearts", confidence: 0.65, boxNorm: [100, 200, 400, 700] },
        ],
        notes: "two overlapping cards",
      }),
      "```",
    ].join("\n");

    const parsed = parseAndNormalizeVlmResponse(raw, 2);
    expect(parsed.notes).toBe("two overlapping cards");
    expect(parsed.cards).toHaveLength(2);
    expect(parsed.cards[0]).toEqual({
      rank: "10",
      suit: "hearts",
      confidence: 0.88,
      boxNorm: [0.1, 0.2, 0.4, 0.7],
    });
    expect(parsed.cards[1]).toEqual({
      rank: "A",
      suit: "spades",
      confidence: 0.91,
      boxNorm: [0.5, 0.2, 0.8, 0.7],
    });
  });

  it("throws on malformed JSON", () => {
    expect(() => parseAndNormalizeVlmResponse("not json at all", 2)).toThrow(/invalid JSON/);
  });

  it("clears hallucinated cards when readableCardFaces is false", () => {
    const res = parseAndNormalizeVlmResponse(
      JSON.stringify({
        notes: "two face-down cards on wooden table",
        readableCardFaces: false,
        cards: [{ rank: "A", suit: "diamonds", confidence: 0.95 }],
      }),
      2
    );
    expect(res.cards).toEqual([]);
    expect(res.notes).toBe("two face-down cards on wooden table");
  });
});

describe("PeelMotionDetector", () => {
  it("clamps ROI coordinates safely", () => {
    expect(computeRoiRect(1000, 500, [0.25, 0.2, 0.75, 0.8])).toEqual({
      x: 250,
      y: 100,
      w: 500,
      h: 300,
    });
    expect(computeRoiRect(1000, 500, null)).toEqual({ x: 0, y: 0, w: 1000, h: 500 });
  });

  it("triggers once after movement settles and ignores movement outside Peel Zone", () => {
    const det = new PeelMotionDetector({
      motionStartMad: 4,
      motionStopMad: 2,
      settleFrames: 3,
      minCooldownMs: 1000,
      gridW: 16,
      gridH: 12,
    });

    const roi: [number, number, number, number] = [0.5, 0.0, 1.0, 1.0];
    const base = makeSolidFrame(120, 80, 40);

    // Baseline frame
    expect(det.update(base, roi, 0).shouldTrigger).toBe(false);

    // Movement ONLY on the left half (outside ROI [0.5..1.0]) must not trigger
    const leftMove = makeSolidFrame(120, 80, 40, { x0: 0, y0: 0, x1: 50, y1: 80, luma: 220 });
    expect(det.update(leftMove, roi, 50).state).toBe("idle");
    expect(det.update(base, roi, 100).shouldTrigger).toBe(false);
    expect(det.update(base, roi, 150).shouldTrigger).toBe(false);
    expect(det.update(base, roi, 200).shouldTrigger).toBe(false);

    // Movement INSIDE the right-half ROI
    const rightCard = makeSolidFrame(120, 80, 40, { x0: 70, y0: 15, x1: 110, y1: 65, luma: 220 });
    const moveStep = det.update(rightCard, roi, 300);
    expect(moveStep.state).toBe("moving");
    expect(moveStep.shouldTrigger).toBe(false);

    // Settle for 3 consecutive still frames
    expect(det.update(rightCard, roi, 350)).toMatchObject({ state: "settling", shouldTrigger: false });
    expect(det.update(rightCard, roi, 400)).toMatchObject({ state: "settling", shouldTrigger: false });
    expect(det.update(rightCard, roi, 1400)).toMatchObject({ state: "settled", shouldTrigger: true });

    // Continued stillness must not re-trigger
    expect(det.update(rightCard, roi, 1500).shouldTrigger).toBe(false);
  });

  it("rejects single-frame flicker, enforces settleMs, and holds settling while busy", () => {
    const det = new PeelMotionDetector({
      motionStartMad: 4,
      motionStopMad: 2,
      minMotionFrames: 2,
      settleFrames: 2,
      settleMs: 300,
      minCooldownMs: 1000,
      gridW: 16,
      gridH: 12,
    });

    const base = makeSolidFrame(80, 60, 40);
    // Subtle 1-frame flicker (< 1.8 * motionStartMad) must NOT enter moving
    const mild = makeSolidFrame(80, 60, 46); // MAD = 6 (>= 4, < 7.2)
    expect(det.update(base, null, 0).state).toBe("idle");
    expect(det.update(mild, null, 50).state).toBe("idle");
    expect(det.update(mild, null, 100).shouldTrigger).toBe(false);
    expect(det.update(mild, null, 500).shouldTrigger).toBe(false);

    // Sustained 2-frame peel motion -> settling -> hold while canTrigger=false -> trigger when free
    const peel = makeSolidFrame(80, 60, 200);
    expect(det.update(peel, null, 600).state).toBe("moving");
    expect(det.update(base, null, 650).state).toBe("moving");
    expect(det.update(base, null, 700)).toMatchObject({ state: "settling", shouldTrigger: false });
    // Enough frames (2) at 750ms, but settleMs (300ms) not met yet
    expect(det.update(base, null, 750)).toMatchObject({ state: "settling", shouldTrigger: false });
    // Elapsed 400ms >= 300ms, but busy (canTrigger=false): must stay settling without dropping trigger
    expect(det.update(base, null, 1100, false)).toMatchObject({ state: "settling", shouldTrigger: false });
    // Single deadband micro-tremor frame must not wipe settling progress
    const tremor = makeSolidFrame(80, 60, 43); // MAD = 3 (in deadband 2..4)
    expect(det.update(tremor, null, 1125, false)).toMatchObject({ state: "settling", shouldTrigger: false });
    // Once canTrigger becomes true and stillness resumes, trigger fires immediately
    expect(det.update(tremor, null, 1150, true)).toMatchObject({ state: "settled", shouldTrigger: true });
  });

  it("ignores persistent whole-frame ambient camera brightness flicker without foreground change", () => {
    const det = new PeelMotionDetector({
      motionStartMad: 2.8,
      motionStopMad: 2.3,
      minMotionFrames: 1,
      settleFrames: 3,
      settleMs: 180,
      minCooldownMs: 1200,
      gridW: 16,
      gridH: 12,
    });

    const fA = makeSolidFrame(80, 60, 180);
    const fB = makeSolidFrame(80, 60, 182.3); // subtle sensor flicker ~2.3 MAD globally, 0% bg diff >= 15
    expect(det.update(fA, null, 0).state).toBe("idle");
    for (let i = 1; i <= 10; i++) {
      const step = det.update(i % 2 === 1 ? fB : fA, null, i * 60);
      expect(step.state).toBe("idle");
      expect(step.isForegroundMotion).toBe(false);
      expect(step.shouldTrigger).toBe(false);
    }
  });
});

function makePred(
  accepted: boolean,
  rankScore: number,
  suitScore: number,
  confidence: number,
  cornerBox = { x: 20, y: 20, w: 30, h: 60 }
): CardPrediction {
  return {
    candidate: {
      cornerBox,
      rankBox: { x: cornerBox.x, y: cornerBox.y, w: 20, h: 30 },
      suitBox: { x: cornerBox.x, y: cornerBox.y + 32, w: 20, h: 24 },
      rankMask: { width: 1, height: 1, data: new Uint8Array([255]) },
      suitMask: { width: 1, height: 1, data: new Uint8Array([255]) },
      isRed: false,
      tiltDeg: 0,
      combinedChromaRed: 0,
      rankChromaRed: 0,
      suitChromaRed: 0,
    },
    rank: "10",
    suit: "diamonds",
    rankScore,
    suitScore,
    confidence,
    accepted,
    rejectReason: accepted ? null : "low_rank_score",
  };
}

describe("CardCornerGate", () => {
  it("rejects border slivers, low-conf noise, and static background without peel motion", () => {
    const gate = new CardCornerGate();
    // 12x36 edge sliver at x=0 with conf=0.59 (like background shadow/curtain)
    const edgeNoise = evaluateCvPredictions(
      [makePred(true, 0.61, 0.56, 0.59, { x: 0, y: 10, w: 12, h: 36 })],
      3.5,
      560,
      315
    );
    expect(edgeNoise.hasCorner).toBe(false);

    // Valid interior box but completely static (MAD=0.5, no recent peel motion)
    const staticBg = evaluateCvPredictions(
      [makePred(true, 0.85, 0.9, 0.88, { x: 100, y: 40, w: 40, h: 80 })],
      0.5,
      560,
      315
    );
    expect(staticBg.hasCorner).toBe(true);
    expect(gate.update(staticBg, 1000)).toMatchObject({ state: "watching", shouldTrigger: false });
  });

  it("ignores face-down / low-score predictions and triggers on peak burst of lifted cards", () => {
    const gate = new CardCornerGate({
      burstWindowMs: 400,
      cooldownMs: 2000,
      minHitsToStart: 2,
      clearFramesToRearm: 2,
    });

    const empty = evaluateCvPredictions([makePred(false, 0.38, 0.42, 0.4)], 8.0);
    expect(empty.hasCorner).toBe(false);
    expect(gate.update(empty, 100)).toMatchObject({ state: "watching", shouldTrigger: false });

    // Immediate strong hit starts burst and captures best frame
    const lift1 = evaluateCvPredictions([makePred(true, 0.85, 0.9, 0.87)], 4.0);
    expect(gate.update(lift1, 200)).toMatchObject({
      state: "bursting",
      captureBest: true,
      shouldTrigger: false,
    });

    // Higher-scoring 2-card frame during burst upgrades captured frame
    const lift2 = evaluateCvPredictions(
      [makePred(true, 0.88, 0.92, 0.9), makePred(true, 0.72, 0.75, 0.73)],
      1.2
    );
    expect(gate.update(lift2, 350)).toMatchObject({
      state: "bursting",
      captureBest: true,
      shouldTrigger: false,
    });

    // Burst window finishes at 600ms (200 + 400) -> fires once and enters cooldown
    expect(gate.update(lift2, 620)).toMatchObject({ state: "cooldown", shouldTrigger: true });

    // Holding cards up stays in cooldown; lowering for 2 checks after cooldown re-arms
    expect(gate.update(lift2, 3000)).toMatchObject({ state: "cooldown", shouldTrigger: false });
    expect(gate.update(empty, 3150)).toMatchObject({ state: "cooldown", shouldTrigger: false });
    expect(gate.update(empty, 3300)).toMatchObject({ state: "watching", shouldTrigger: false });
  });

  it("triggers immediately on quick slight lift and drop using captured peak frame", () => {
    const gate = new CardCornerGate({
      burstWindowMs: 450,
      cooldownMs: 2000,
      minHitsToStart: 2,
      clearFramesToRearm: 2,
    });

    const strong = evaluateCvPredictions([makePred(true, 0.78, 0.82, 0.8)], 3.0);
    const none = evaluateCvPredictions([], 5.0);

    expect(gate.update(strong, 100)).toMatchObject({ state: "bursting", captureBest: true });
    // Cards lowered right away after brief 200ms check -> triggers on the captured peak frame
    expect(gate.update(none, 300)).toMatchObject({
      state: "cooldown",
      captureBest: false,
      shouldTrigger: true,
    });
  });

  it("rejects oversized bedsheet/background contours and suppresses triggers when motionActive is false", () => {
    const gate = new CardCornerGate();
    // 260x200 wrinkle on a 560x315 crop is larger than a real card corner -> rejected
    const oversized = evaluateCvPredictions(
      [makePred(true, 0.85, 0.9, 0.88, { x: 20, y: 20, w: 260, h: 200 })],
      2.5,
      560,
      315,
      true
    );
    expect(oversized.hasCorner).toBe(false);

    // Real corner size, but motionActive is explicitly false (static ambient sensor noise)
    const staticNoMotion = evaluateCvPredictions(
      [makePred(true, 0.85, 0.9, 0.88, { x: 100, y: 40, w: 40, h: 80 })],
      2.4,
      560,
      315,
      false
    );
    expect(gate.update(staticNoMotion, 1000)).toMatchObject({
      state: "watching",
      shouldTrigger: false,
    });
  });

  it("captures single-frame shape-only rapid peel followed immediately by card drop", () => {
    const gate = new CardCornerGate();
    // Single tilted/shadowed corner (rankScore=0.55, suitScore=0.58, conf=0.57) during gentle motion
    const singleShape = evaluateCvPredictions([makePred(false, 0.55, 0.58, 0.57)], 1.6);
    expect(singleShape.hasCorner).toBe(true);

    const hit1 = gate.update(singleShape, 100);
    expect(hit1.captureBest).toBe(true);

    // Next check after 80ms sees cards already dropped flat back down
    const dropped = evaluateCvPredictions([], 4.0);
    const hit2 = gate.update(dropped, 180);
    expect(hit2.shouldTrigger).toBe(true);
    expect(hit2.state).toBe("cooldown");
  });
});

describe("RollingFrameBuffer", () => {
  it("selects the exposed card apex frame over post-drop settled frames and ignores empty dark motion", () => {
    const buf = new RollingFrameBuffer(10, 1500);
    const calmBase = makeSolidFrame(100, 80, 35);
    const exposedApex = makeSolidFrame(100, 80, 35, { x0: 25, y0: 20, x1: 85, y1: 65, luma: 230 });
    for (let y = 30; y < 55; y++) {
      for (let x = 40; x < 46; x++) {
        const p = (y * exposedApex.width + x) * 4;
        exposedApex.data[p] = 15;
        exposedApex.data[p + 1] = 15;
        exposedApex.data[p + 2] = 15;
      }
    }
    const postDropFlat = makeSolidFrame(100, 80, 36);

    buf.push({
      frame: calmBase,
      timestampMs: 100,
      mad: 0.4,
      quality: assessBrowserCropQuality(calmBase),
      candidateCount: 0,
      acceptedCount: 0,
      shapeCount: 0,
      cvScore: 0,
    });
    buf.push({
      frame: exposedApex,
      timestampMs: 220,
      mad: 8.5,
      quality: assessBrowserCropQuality(exposedApex),
      candidateCount: 1,
      acceptedCount: 0,
      shapeCount: 0,
      cvScore: 0,
    });
    buf.push({
      frame: postDropFlat,
      timestampMs: 360,
      mad: 1.0,
      quality: assessBrowserCropQuality(postDropFlat),
      candidateCount: 0,
      acceptedCount: 0,
      shapeCount: 0,
      cvScore: 0,
    });

    const selected = buf.selectBestInWindow(180, 380);
    expect(selected).not.toBeNull();
    expect(selected!.hasCardEvidence).toBe(true);
    expect(selected!.entry.timestampMs).toBe(220);

    // Pure dark hand wave with zero white card delta or candidates sets hasCardEvidence = false
    const emptyBuf = new RollingFrameBuffer(10, 1500);
    const darkHand = makeSolidFrame(100, 80, 55);
    emptyBuf.push({
      frame: calmBase,
      timestampMs: 100,
      mad: 0.3,
      quality: assessBrowserCropQuality(calmBase),
      candidateCount: 0,
      acceptedCount: 0,
      shapeCount: 0,
      cvScore: 0,
    });
    emptyBuf.push({
      frame: darkHand,
      timestampMs: 200,
      mad: 9.0,
      quality: assessBrowserCropQuality(darkHand),
      candidateCount: 0,
      acceptedCount: 0,
      shapeCount: 0,
      cvScore: 0,
    });
    const noCardSel = emptyBuf.selectBestInWindow(160, 250);
    expect(noCardSel!.hasCardEvidence).toBe(false);
  });
});

describe("VLM Provider Adapters", () => {
  it("parses image base64 magic bytes and data URLs", () => {
    expect(parseImageBase64Payload("data:image/png;base64,AAAA")).toEqual({
      mimeType: "image/png",
      base64: "AAAA",
    });
    const pngHead = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a]).toString("base64");
    expect(parseImageBase64Payload(pngHead).mimeType).toBe("image/png");
  });

  it("calls Gemini REST API with x-goog-api-key and structured output", async () => {
    let seenUrl = "";
    let seenHeaders: Record<string, string> = {};
    let seenBody: Record<string, unknown> = {};

    const res = await identifyCardsWithVlm(
      { imageBase64: "data:image/jpeg;base64,/9j/4AAQ", provider: "gemini" },
      {
        env: { GEMINI_API_KEY: "test-gem-key" },
        fetchFn: async (url, init) => {
          seenUrl = url;
          seenHeaders = (init?.headers ?? {}) as Record<string, string>;
          seenBody = JSON.parse(String(init?.body ?? "{}"));
          return new Response(
            JSON.stringify({
              candidates: [
                {
                  content: {
                    parts: [
                      {
                        text: JSON.stringify({
                          cards: [{ rank: "Q", suit: "hearts", confidence: 0.94 }],
                          notes: "clear peel",
                        }),
                      },
                    ],
                  },
                },
              ],
            }),
            { status: 200 }
          );
        },
      }
    );

    expect(seenUrl).toContain("/v1beta/models/gemini-2.5-flash:generateContent");
    expect(seenHeaders["x-goog-api-key"]).toBe("test-gem-key");
    expect((seenBody.generationConfig as { responseMimeType: string }).responseMimeType).toBe(
      "application/json"
    );
    expect(res.cards).toEqual([{ rank: "Q", suit: "hearts", confidence: 0.94 }]);
  });

  it("calls Ollama and falls back to format:json if schema format returns 400", async () => {
    const formats: unknown[] = [];

    const res = await identifyCardsWithVlm(
      { imageBase64: "AAAA", provider: "ollama", model: "moondream" },
      {
        env: {},
        fetchFn: async (_url, init) => {
          const parsed = JSON.parse(String(init?.body ?? "{}"));
          formats.push(parsed.format);
          if (formats.length === 1) {
            return new Response("invalid format", { status: 400 });
          }
          return new Response(
            JSON.stringify({
              message: {
                content: JSON.stringify({
                  cards: [{ rank: "K", suit: "spades", confidence: 0.9 }],
                  notes: "ok",
                }),
              },
            }),
            { status: 200 }
          );
        },
      }
    );

    expect(formats).toHaveLength(2);
    expect(typeof formats[0]).toBe("object");
    expect(formats[1]).toBe("json");
    expect(res.cards[0]).toMatchObject({ rank: "K", suit: "spades" });
  });

  it("calls local OpenAI-compatible server without API key and falls back if json_schema is unsupported", async () => {
    const calls: Array<{ url: string; hasSchema: boolean }> = [];

    const res = await identifyCardsWithVlm(
      {
        imageBase64: "AAAA",
        provider: "openai",
        baseUrl: "http://127.0.0.1:1234/v1",
        model: "qwen2.5-vl-7b",
      },
      {
        env: {},
        fetchFn: async (url, init) => {
          const body = JSON.parse(String(init?.body ?? "{}"));
          calls.push({ url, hasSchema: Boolean(body.response_format) });
          if (calls.length === 1) {
            return new Response("json_schema unsupported", { status: 400 });
          }
          return new Response(
            JSON.stringify({
              choices: [
                {
                  message: {
                    content: '{"cards":[{"rank":"7","suit":"clubs","confidence":0.87}],"notes":"local"}',
                  },
                },
              ],
            }),
            { status: 200 }
          );
        },
      }
    );

    expect(calls).toEqual([
      { url: "http://127.0.0.1:1234/v1/chat/completions", hasSchema: true },
      { url: "http://127.0.0.1:1234/v1/chat/completions", hasSchema: false },
    ]);
    expect(res.cards[0]).toMatchObject({ rank: "7", suit: "clubs" });
  });

  it("propagates caller abort signal to fetchFn", async () => {
    const caller = new AbortController();
    let seenAborted = false;

    await expect(
      identifyCardsWithVlm(
        { imageBase64: "AAAA", provider: "ollama" },
        {
          signal: caller.signal,
          fetchFn: async (_url, init) => {
            caller.abort(new Error("client closed"));
            seenAborted = Boolean(init?.signal?.aborted);
            throw init?.signal?.reason ?? new Error("aborted");
          },
        }
      )
    ).rejects.toThrow(/client closed|aborted/);

    expect(seenAborted).toBe(true);
  });

  it("scores browser frame quality and rejects flat blurred crops", () => {
    const flat = makeSolidFrame(120, 80, 128);
    const qFlat = assessBrowserCropQuality(flat);
    expect(qFlat.passed).toBe(false);
    expect(qFlat.rejectReason).toMatch(/blurred/);

    const sharp = makeSolidFrame(120, 80, 35, { x0: 20, y0: 15, x1: 100, y1: 65, luma: 235 });
    // Paint high-contrast crisp ink edges inside the white card patch
    for (let y = 25; y < 50; y++) {
      for (let x = 35; x < 42; x++) {
        const p = (y * sharp.width + x) * 4;
        sharp.data[p] = 15;
        sharp.data[p + 1] = 15;
        sharp.data[p + 2] = 15;
      }
    }
    const qSharp = assessBrowserCropQuality(sharp);
    expect(qSharp.passed).toBe(true);
    expect(qSharp.sharpness).toBeGreaterThan(20);
  });

  it("executes direct browser LLM calls via shared clientCore for Ollama and Gemini", async () => {
    const endpoints: string[] = [];
    const resLocal = await executeDirectVlmIdentify(
      {
        imageBase64: "data:image/jpeg;base64,/9j/4AAQ",
        provider: "ollama",
        model: "qwen2.5vl:3b",
        baseUrl: "http://127.0.0.1:11434",
      },
      {
        fetchFn: async (url) => {
          endpoints.push(url);
          return new Response(
            JSON.stringify({
              message: {
                content: JSON.stringify({
                  readableCardFaces: true,
                  notes: "Ace of spades",
                  cards: [{ rank: "A", suit: "spades", confidence: 0.94 }],
                }),
              },
            }),
            { status: 200 }
          );
        },
      }
    );
    expect(resLocal.cards[0]).toMatchObject({ rank: "A", suit: "spades" });

    const resCloud = await executeDirectVlmIdentify(
      {
        imageBase64: "data:image/jpeg;base64,/9j/4AAQ",
        provider: "gemini",
        model: "gemini-2.5-flash",
        baseUrl: "https://generativelanguage.googleapis.com",
        apiKey: "user-device-key",
      },
      {
        fetchFn: async (url) => {
          endpoints.push(url);
          return new Response(
            JSON.stringify({
              candidates: [
                {
                  content: {
                    parts: [
                      {
                        text: JSON.stringify({
                          readableCardFaces: true,
                          notes: "King of diamonds",
                          cards: [{ rank: "K", suit: "diamonds", confidence: 0.92 }],
                        }),
                      },
                    ],
                  },
                },
              ],
            }),
            { status: 200 }
          );
        },
      }
    );
    expect(resCloud.cards[0]).toMatchObject({ rank: "K", suit: "diamonds" });
    expect(endpoints).toEqual([
      "http://127.0.0.1:11434/api/chat",
      "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
    ]);
  });

  it("calls Anthropic directly with browser CORS header and normalizes response", async () => {
    const capturedCalls: Array<{ url: string; headers: Record<string, string>; body: any }> = [];
    const fetchMock = async (url: string, init?: RequestInit) => {
      capturedCalls.push({
        url,
        headers: (init?.headers ?? {}) as Record<string, string>,
        body: init?.body ? JSON.parse(String(init.body)) : undefined,
      });
      return new Response(
        JSON.stringify({
          content: [
            {
              type: "text",
              text: JSON.stringify({
                cards: [
                  { rank: "10", suit: "diamonds", confidence: 0.96 },
                  { rank: "J", suit: "clubs", confidence: 0.94 },
                ],
                notes: "clear corner peek",
              }),
            },
          ],
        }),
        { status: 200 }
      );
    };

    const res = await executeDirectVlmIdentify(
      {
        imageBase64: "data:image/jpeg;base64,BBBB",
        provider: "anthropic",
        model: "claude-sonnet-4-20250514",
        baseUrl: "https://api.anthropic.com",
        apiKey: "sk-ant-api03-test-valid-key-1234567890",
        maxCards: 2,
      },
      { fetchFn: fetchMock }
    );

    expect(res.ok).toBe(true);
    expect(res.provider).toBe("anthropic");
    expect(res.cards).toHaveLength(2);
    expect(res.cards[0]).toMatchObject({ rank: "10", suit: "diamonds" });
    expect(res.cards[1]).toMatchObject({ rank: "J", suit: "clubs" });
    expect(capturedCalls).toHaveLength(1);
    expect(capturedCalls[0].url).toBe("https://api.anthropic.com/v1/messages");
    expect(capturedCalls[0].headers["x-api-key"]).toBe("sk-ant-api03-test-valid-key-1234567890");
    expect(capturedCalls[0].headers["anthropic-version"]).toBe("2023-06-01");
    expect(capturedCalls[0].headers["anthropic-dangerous-direct-browser-access"]).toBe("true");
    expect(capturedCalls[0].body.messages[0].content[0]).toMatchObject({
      type: "image",
      source: { type: "base64", media_type: "image/jpeg", data: "BBBB" },
    });
  });
});

describe("BYOK Key Format Validation", () => {
  it("validates provider prefixes, blocks placeholders, and allows keyless local Ollama", () => {
    expect(validateByokKeyFormat("ollama", "http://127.0.0.1:11434", "").valid).toBe(true);
    expect(validateByokKeyFormat("custom", "http://127.0.0.1:1234/v1", "").valid).toBe(true);
    expect(validateByokKeyFormat("openai", "https://api.openai.com/v1", "").valid).toBe(false);
    expect(
      validateByokKeyFormat("openai", "https://api.openai.com/v1", "sk-ant-api03-wrong-provider-12345")
        .valid
    ).toBe(false);
    expect(
      validateByokKeyFormat("openai", "https://api.openai.com/v1", "sk-proj-valid-openai-key-12345678")
        .valid
    ).toBe(true);
    expect(
      validateByokKeyFormat("anthropic", "https://api.anthropic.com", "sk-ant-api03-valid-key-123456789")
        .valid
    ).toBe(true);
    expect(
      validateByokKeyFormat("gemini", "https://generativelanguage.googleapis.com", "AIzaSyValidGeminiKeyExample123456")
        .valid
    ).toBe(true);
    expect(
      validateByokKeyFormat("custom", "https://openrouter.ai/api/v1", "sk-or-v1-validcustomkey")
        .valid
    ).toBe(true);
    expect(
      validateByokKeyFormat("openai", "https://api.openai.com/v1", "your-api-key")
        .valid
    ).toBe(false);
    expect(
      validateByokKeyFormat("openai", "https://api.openai.com/v1", "sk-proj has spaces")
        .valid
    ).toBe(false);
  });
});

describe("Low-Light Shadow Lift Enhancement", () => {
  it("lifts shadowed cardstock while preserving dark black ink contrast and red suit hue", () => {
    // Pixels: [black ink (10,10,10), dim shadowed card white (70,70,70), dim red heart (110,22,22)]
    const raw = new Uint8ClampedArray([
      10, 10, 10, 255,
      70, 70, 70, 255,
      110, 22, 22, 255,
    ]);

    const zeroCopy = new Uint8ClampedArray(raw);
    enhanceLowLightRgbaInPlace(zeroCopy, 0);
    expect(Array.from(zeroCopy)).toEqual(Array.from(raw));

    const boosted = new Uint8ClampedArray(raw);
    enhanceLowLightRgbaInPlace(boosted, 70);

    // Black ink stays dark while shadowed white cardstock becomes substantially brighter
    expect(boosted[0]).toBeLessThan(20);
    expect(boosted[4]).toBeGreaterThan(125);
    expect(boosted[4] - boosted[0]).toBeGreaterThan(raw[4] - raw[0]);

    // Red suit preserves strong R > G color separation
    expect(boosted[8]).toBeGreaterThan(raw[8]);
    expect(boosted[8] - boosted[9]).toBeGreaterThan(85);
    expect(boosted[11]).toBe(255);
  });
});
