import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { PNG } from "pngjs";
import request from "supertest";
import { afterEach, describe, expect, it } from "vitest";
import { createApp } from "../src/server/app.js";

function copyDefaultsInto(tmpTemplates: string): void {
  const src = path.join(process.cwd(), "templates", "default");
  const dst = path.join(tmpTemplates, "default");
  fs.cpSync(src, dst, { recursive: true });
}

describe("Express V0 API", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    for (const d of tempDirs) {
      fs.rmSync(d, { recursive: true, force: true });
    }
    tempDirs.length = 0;
  });

  it("serves health and template catalog", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-v0-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const app = createApp({ templatesRoot: tmp, staticDir: path.join(tmp, "missing") });
    const health = await request(app).get("/api/health");
    expect(health.status).toBe(200);
    expect(health.body.ok).toBe(true);
    expect(health.body.templates).toEqual({ calibratedRanks: 0, calibratedSuits: 0 });

    const tpls = await request(app).get("/api/templates");
    expect(tpls.status).toBe(200);
    expect(tpls.body.ranks.length).toBeGreaterThanOrEqual(13);
    expect(tpls.body.suits.length).toBe(4);
  });

  it("saves and clears deck calibration templates", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-v0-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const app = createApp({ templatesRoot: tmp, staticDir: path.join(tmp, "missing") });
    const dummyMask = { width: 8, height: 8, pixels: new Array(64).fill(1) };

    const cal = await request(app)
      .post("/api/templates/calibrate")
      .send({ cardCode: "Qh", rankMask: dummyMask, suitMask: dummyMask });

    expect(cal.status).toBe(200);
    expect(cal.body.ok).toBe(true);
    expect(cal.body.templates.calibratedSummary).toEqual({ ranks: 1, suits: 1 });
    expect(fs.existsSync(path.join(tmp, "deck", "ranks", "Q.png"))).toBe(true);
    expect(fs.existsSync(path.join(tmp, "deck", "suits", "hearts.png"))).toBe(true);

    const del = await request(app).delete("/api/templates/deck");
    expect(del.status).toBe(200);
    expect(del.body.templates.calibratedSummary).toEqual({ ranks: 0, suits: 0 });
  });

  it("runs server-side frame detection via POST /api/detect-frame", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-v0-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const app = createApp({ templatesRoot: tmp, staticDir: path.join(tmp, "missing") });
    const png = new PNG({ width: 120, height: 80 });
    for (let i = 0; i < 120 * 80 * 4; i += 4) {
      png.data[i] = 30;
      png.data[i + 1] = 30;
      png.data[i + 2] = 30;
      png.data[i + 3] = 255;
    }
    const base64 = PNG.sync.write(png).toString("base64");

    const res = await request(app).post("/api/detect-frame").send({ imageBase64: base64 });
    expect(res.status).toBe(200);
    expect(res.body.width).toBe(120);
    expect(res.body.height).toBe(80);
    expect(Array.isArray(res.body.detections)).toBe(true);
  });

  it("exposes non-secret VLM config and handles /api/vlm/identify", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-v0-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      vlmOptions: {
        env: { GEMINI_API_KEY: "super-secret-value" },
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
                            { rank: "A", suit: "spades", confidence: 0.96 },
                            { rank: "K", suit: "hearts", confidence: 0.93 },
                          ],
                          notes: "peel complete",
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

    const cfgRes = await request(app).get("/api/vlm/config");
    expect(cfgRes.status).toBe(200);
    expect(cfgRes.body.defaultProvider).toBe("gemini");
    expect(cfgRes.body.hasGeminiKey).toBe(true);
    expect(cfgRes.body.hasOpenaiKey).toBe(false);
    expect(JSON.stringify(cfgRes.body)).not.toContain("super-secret-value");

    const badReq = await request(app).post("/api/vlm/identify").send({});
    expect(badReq.status).toBe(400);

    const idRes = await request(app)
      .post("/api/vlm/identify")
      .send({ imageBase64: "data:image/jpeg;base64,/9j/4AAQ" });
    expect(idRes.status).toBe(200);
    expect(idRes.body.ok).toBe(true);
    expect(idRes.body.cards).toHaveLength(2);
    expect(idRes.body.cards[0]).toMatchObject({ rank: "A", suit: "spades" });

    const evtRes = await request(app)
      .post("/api/recognition/events")
      .send({
        event_id: "evt_001",
        table_id: "table_01",
        seat_id: "seat_03",
        camera_id: "camera_01",
        timestamp: "2026-12-15T22:30:00Z",
        image: "data:image/jpeg;base64,/9j/4AAQ",
        publishToOverlay: true,
      });
    expect(evtRes.status).toBe(200);
    expect(evtRes.body).toMatchObject({
      event_id: "evt_001",
      table_id: "table_01",
      seat_id: "seat_03",
      camera_id: "camera_01",
      status: "success",
      card: "AS KH",
      confidence: 0.96,
    });

    const overlayState = await request(app).get("/api/overlay/state");
    expect(overlayState.body.displayed.config.playerName).toBe("seat_03");
    expect(overlayState.body.displayed.cards).toHaveLength(2);

    // Multi-camera seat sync + independent second seat recognition preserves both seats
    const syncRes = await request(app)
      .post("/api/overlay/seats")
      .send({
        seats: [
          { seat_id: "seat_03", camera_id: "camera_01", player_name: "Seat 3", camera_connected: true },
          { seat_id: "seat_04", camera_id: "camera_02", player_name: "Seat 4", camera_connected: true },
        ],
      });
    expect(syncRes.status).toBe(200);
    expect(syncRes.body.displayed.seats).toHaveLength(2);

    const evt2Res = await request(app)
      .post("/api/recognition/events")
      .send({
        event_id: "evt_002",
        table_id: "table_01",
        seat_id: "seat_04",
        camera_id: "camera_02",
        playerName: "Seat 4",
        timestamp: "2026-12-16T00:05:00Z",
        image: "data:image/jpeg;base64,/9j/4AAQ",
        publishToOverlay: true,
      });
    expect(evt2Res.status).toBe(200);

    const multiState = await request(app).get("/api/overlay/state");
    expect(multiState.body.displayed.seats).toHaveLength(2);
    expect(multiState.body.displayed.seats[0].seatId).toBe("seat_03");
    expect(multiState.body.displayed.seats[0].cards).toHaveLength(2);
    expect(multiState.body.displayed.seats[1].seatId).toBe("seat_04");
    expect(multiState.body.displayed.seats[1].cards).toHaveLength(2);

    // Separate table room IDs keep overlays completely isolated between web visitors
    await request(app)
      .post("/api/overlay/seats")
      .send({
        tableId: "room_alice",
        seats: [{ seatId: "seat_01", playerName: "Alice", connected: true }],
      });
    await request(app)
      .post("/api/recognition/events")
      .send({
        event_id: "evt_alice",
        table_id: "room_alice",
        seat_id: "seat_01",
        playerName: "Alice",
        image: "data:image/jpeg;base64,/9j/4AAQ",
        publishToOverlay: true,
      });

    const aliceState = await request(app).get("/api/overlay/state?table=room_alice");
    expect(aliceState.body.displayed.seats).toHaveLength(1);
    expect(aliceState.body.displayed.seats[0].playerName).toBe("Alice");
    const bobState = await request(app).get("/api/overlay/state?table=room_bob");
    expect(bobState.body.displayed.seats).toEqual([]);
  });

  it("rejects client API keys on backend endpoints to enforce BYOK zero-key isolation", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-v0-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    let remoteCalled = false;
    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      vlmOptions: {
        env: { GEMINI_API_KEY: "server-only-key" },
        fetchFn: async () => {
          remoteCalled = true;
          return new Response("{}", { status: 200 });
        },
      },
    });

    const vlmRes = await request(app).post("/api/vlm/identify").send({
      imageBase64: "data:image/jpeg;base64,/9j/4AAQ",
      provider: "openai",
      apiKey: "sk-user-secret-must-never-reach-backend",
    });
    expect(vlmRes.status).toBe(400);
    expect(vlmRes.body.error).toMatch(/BYOK/i);

    const evtRes = await request(app).post("/api/recognition/events").send({
      event_id: "evt_byok_reject",
      table_id: "table_01",
      seat_id: "seat_01",
      camera_id: "camera_01",
      image: "data:image/jpeg;base64,/9j/4AAQ",
      provider: "anthropic",
      apiKey: "sk-ant-user-secret-must-never-reach-backend",
    });
    expect(evtRes.status).toBe(400);
    expect(evtRes.body.error).toMatch(/BYOK/i);
    expect(remoteCalled).toBe(false);
  });
});
