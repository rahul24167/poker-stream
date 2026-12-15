import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import request from "supertest";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createApp } from "../src/server/app.js";
import { OverlayHub, sanitizeOverlayCards } from "../src/server/overlayHub.js";

function copyDefaultsInto(tmpTemplates: string): void {
  const src = path.join(process.cwd(), "templates", "default");
  const dst = path.join(tmpTemplates, "default");
  fs.cpSync(src, dst, { recursive: true });
}

describe("OverlayHub & Stream Delay Queue", () => {
  const hubs: OverlayHub[] = [];

  afterEach(() => {
    vi.useRealTimers();
    for (const hub of hubs) {
      hub.dispose();
    }
    hubs.length = 0;
  });

  it("sanitizes cards and publishes immediately when delaySec is 0", () => {
    const hub = new OverlayHub();
    hubs.push(hub);

    const cards = sanitizeOverlayCards([
      { rank: "ace", suit: "♠", confidence: 0.95 },
      { rank: "10", suit: "H", confidence: 0.9 },
      { rank: "bad", suit: "hearts" },
    ]);
    expect(cards).toHaveLength(2);

    const snap = hub.publishCards(cards);
    expect(snap.displayed.cards).toHaveLength(2);
    expect(snap.displayed.visible).toBe(true);
    expect(snap.displayed.pendingCount).toBe(0);

    const cleared = hub.resetHand();
    expect(cleared.displayed.cards).toEqual([]);
    expect(cleared.displayed.visible).toBe(false);
  });

  it("queues card reveals and resets accurately with configured delaySec", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-14T18:00:00Z"));
    const hub = new OverlayHub();
    hubs.push(hub);

    hub.updateConfig({ delaySec: 15, playerName: "Alex", fourColor: true, position: "bottom-right" });
    const queued = hub.publishCards([{ rank: "Q", suit: "hearts", confidence: 0.94 }]);

    expect(queued.live.cards).toHaveLength(1);
    expect(queued.displayed.cards).toEqual([]);
    expect(queued.displayed.pendingCount).toBe(1);
    expect(queued.displayed.nextDeliverAt).toBe(Date.now() + 15_000);

    vi.advanceTimersByTime(14_999);
    expect(hub.getSnapshot().displayed.cards).toEqual([]);

    vi.advanceTimersByTime(1);
    const revealed = hub.getSnapshot();
    expect(revealed.displayed.cards).toEqual([{ rank: "Q", suit: "hearts", confidence: 0.94 }]);
    expect(revealed.displayed.pendingCount).toBe(0);
    expect(revealed.displayed.config.fourColor).toBe(true);
    expect(revealed.displayed.config.position).toBe("bottom-right");

    // Delayed reset keeps cards visible until delay expires
    hub.resetHand(false);
    expect(hub.getSnapshot().displayed.cards).toHaveLength(1);
    vi.advanceTimersByTime(15_000);
    expect(hub.getSnapshot().displayed.cards).toEqual([]);

    // Immediate clear bypasses delay
    hub.publishCards([{ rank: "K", suit: "clubs", confidence: 0.9 }]);
    expect(hub.getSnapshot().displayed.pendingCount).toBe(1);
    const clearedNow = hub.resetHand(true);
    expect(clearedNow.displayed.pendingCount).toBe(0);
    expect(clearedNow.displayed.cards).toEqual([]);
  });
});

describe("Express OBS Overlay Routes & SSE", () => {
  const tempDirs: string[] = [];
  const hubs: OverlayHub[] = [];

  afterEach(() => {
    for (const hub of hubs) hub.dispose();
    hubs.length = 0;
    for (const d of tempDirs) fs.rmSync(d, { recursive: true, force: true });
    tempDirs.length = 0;
  });

  it("handles /api/overlay/config, publish, reset, and publishToOverlay on /api/vlm/identify", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-obs-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const hub = new OverlayHub();
    hubs.push(hub);

    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      overlayHub: hub,
      vlmOptions: {
        env: { GEMINI_API_KEY: "secret" },
        fetchFn: async () =>
          new Response(
            JSON.stringify({
              candidates: [
                {
                  content: {
                    parts: [
                      {
                        text: JSON.stringify({
                          cards: [
                            { rank: "A", suit: "diamonds", confidence: 0.97 },
                            { rank: "K", suit: "spades", confidence: 0.92 },
                          ],
                          notes: "ok",
                        }),
                      },
                    ],
                  },
                },
              ],
            }),
            { status: 200 }
          ),
      },
    });

    const cfgRes = await request(app)
      .post("/api/overlay/config")
      .send({ playerName: "Hero", fourColor: true, scale: 1.25 });
    expect(cfgRes.status).toBe(200);
    expect(cfgRes.body.displayed.config.fourColor).toBe(true);
    expect(cfgRes.body.displayed.config.scale).toBe(1.25);

    const idRes = await request(app)
      .post("/api/vlm/identify")
      .send({ imageBase64: "data:image/jpeg;base64,/9j/4AAQ", publishToOverlay: true });
    expect(idRes.status).toBe(200);

    const stateRes = await request(app).get("/api/overlay/state");
    expect(stateRes.status).toBe(200);
    expect(stateRes.body.displayed.cards).toHaveLength(2);
    expect(stateRes.body.displayed.cards[0]).toMatchObject({ rank: "A", suit: "diamonds" });

    const resetRes = await request(app).post("/api/overlay/reset").send({ immediate: true });
    expect(resetRes.status).toBe(200);
    expect(resetRes.body.displayed.cards).toEqual([]);
  });

  it("streams initial state over SSE and tracks OBS viewers separately from control clients", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-sse-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const hub = new OverlayHub({ heartbeatMs: 0 });
    hubs.push(hub);
    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      overlayHub: hub,
    });

    const server = http.createServer(app);
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const addr = server.address() as { port: number };

    try {
      const firstChunk = await new Promise<string>((resolve, reject) => {
        const req = http.get(
          `http://127.0.0.1:${addr.port}/api/overlay/stream`,
          (res) => {
            expect(res.headers["content-type"]).toContain("text/event-stream");
            res.on("data", (chunk: Buffer) => {
              const txt = chunk.toString("utf8");
              if (txt.includes("event: state")) {
                req.destroy();
                resolve(txt);
              }
            });
          }
        );
        req.on("error", reject);
      });

      expect(firstChunk).toContain("event: state");
      expect(firstChunk).toContain('"clientsConnected":1');
    } finally {
      hub.dispose();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it("shows as many seats as connected cameras and preserves independent seat reveals", () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date("2026-12-16T00:05:00Z"));
    const hub = new OverlayHub();
    hubs.push(hub);

    const synced = hub.syncConnectedSeats([
      { seatId: "seat_01", cameraId: "camera_01", playerName: "Seat 1 (Hero)", connected: true },
      { seatId: "seat_02", cameraId: "camera_02", playerName: "Seat 2", connected: true },
    ]);
    expect(synced.displayed.visible).toBe(true);
    expect(synced.displayed.seats.map((s) => s.seatId)).toEqual(["seat_01", "seat_02"]);

    hub.publishSeatCards({
      seatId: "seat_01",
      cameraId: "camera_01",
      playerName: "Seat 1 (Hero)",
      cards: [
        { rank: "A", suit: "hearts", confidence: 0.9 },
        { rank: "9", suit: "spades", confidence: 0.9 },
      ],
    });
    const afterTwo = hub.publishSeatCards({
      seatId: "seat_02",
      cameraId: "camera_02",
      playerName: "Seat 2",
      cards: [
        { rank: "K", suit: "clubs", confidence: 0.92 },
        { rank: "Q", suit: "diamonds", confidence: 0.91 },
      ],
    });
    expect(afterTwo.displayed.seats).toHaveLength(2);
    expect(afterTwo.displayed.seats[0].cards.map((c) => `${c.rank}${c.suit[0]}`)).toEqual(["Ah", "9s"]);
    expect(afterTwo.displayed.seats[1].cards.map((c) => `${c.rank}${c.suit[0]}`)).toEqual(["Kc", "Qd"]);

    // Disconnecting camera 2 drops seat_02 while keeping seat_01 intact
    const oneCam = hub.syncConnectedSeats([
      { seatId: "seat_01", cameraId: "camera_01", playerName: "Seat 1 (Hero)", connected: true },
      { seatId: "seat_02", cameraId: "camera_02", playerName: "Seat 2", connected: false },
    ]);
    expect(oneCam.displayed.seats.map((s) => s.seatId)).toEqual(["seat_01"]);
    expect(oneCam.displayed.seats[0].cards).toHaveLength(2);

    // Reconnecting camera 2 + adding camera 3 scales to 3 seats cleanly
    const threeCams = hub.syncConnectedSeats([
      { seatId: "seat_01", cameraId: "camera_01", playerName: "Seat 1 (Hero)", connected: true },
      { seatId: "seat_02", cameraId: "camera_02", playerName: "Seat 2", connected: true },
      { seatId: "seat_03", cameraId: "camera_03", playerName: "Seat 3", connected: true },
    ]);
    expect(threeCams.displayed.seats.map((s) => s.seatId)).toEqual(["seat_01", "seat_02", "seat_03"]);
  });
});
