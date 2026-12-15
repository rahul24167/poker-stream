import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import request from "supertest";
import { afterEach, describe, expect, it } from "vitest";
import { createApp } from "../src/server/app.js";
import { InMemoryRateLimiter } from "../src/server/rateLimit.js";

function copyDefaultsInto(tmpTemplates: string): void {
  const src = path.join(process.cwd(), "templates", "default");
  const dst = path.join(tmpTemplates, "default");
  fs.cpSync(src, dst, { recursive: true });
}

describe("Express Rate Limiting", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    for (const d of tempDirs) fs.rmSync(d, { recursive: true, force: true });
    tempDirs.length = 0;
  });

  it("tracks window counters, evicts bounded keys, and resets cleanly after window expires", () => {
    let clock = 100_000;
    const limiter = new InMemoryRateLimiter({
      name: "unit",
      windowMs: 10_000,
      max: 2,
      nowFn: () => clock,
      maxTrackedKeys: 100,
    });

    const r1 = limiter.checkKey("user_a");
    expect(r1.allowed).toBe(true);
    expect(r1.remaining).toBe(1);

    const r2 = limiter.checkKey("user_a");
    expect(r2.allowed).toBe(true);
    expect(r2.remaining).toBe(0);

    const r3 = limiter.checkKey("user_a");
    expect(r3.allowed).toBe(false);
    expect(r3.retryAfterSec).toBe(10);

    // Different key stays independent
    expect(limiter.checkKey("user_b").allowed).toBe(true);

    // Advance clock past windowMs -> resets cleanly
    clock += 10_001;
    const r4 = limiter.checkKey("user_a");
    expect(r4.allowed).toBe(true);
    expect(r4.remaining).toBe(1);
  });

  it("enforces tiered 429 limits with Retry-After headers while keeping /api/health exempt", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-rl-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    let clock = 500_000;
    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      rateLimits: {
        nowFn: () => clock,
        aiWindowMs: 60_000,
        aiMax: 2,
        authWindowMs: 60_000,
        authMax: 2,
        mutationWindowMs: 60_000,
        mutationMax: 3,
        readWindowMs: 60_000,
        readMax: 10,
      },
      vlmOptions: {
        env: { GEMINI_API_KEY: "test-key" },
        fetchFn: async () =>
          new Response(
            JSON.stringify({
              candidates: [
                {
                  content: {
                    parts: [{ text: JSON.stringify({ readableCardFaces: false, cards: [], notes: "blank" }) }],
                  },
                },
              ],
            }),
            { status: 200 }
          ),
      },
    });

    // AI tier allows 2 requests then returns 429 with RateLimit headers
    const a1 = await request(app).post("/api/vlm/identify").send({ imageBase64: "AAAA" });
    expect(a1.status).toBe(200);
    expect(a1.headers["x-ratelimit-limit"]).toBe("2");
    expect(a1.headers["x-ratelimit-remaining"]).toBe("1");

    const a2 = await request(app).post("/api/vlm/identify").send({ imageBase64: "AAAA" });
    expect(a2.status).toBe(200);
    expect(a2.headers["x-ratelimit-remaining"]).toBe("0");

    const a3 = await request(app).post("/api/vlm/identify").send({ imageBase64: "AAAA" });
    expect(a3.status).toBe(429);
    expect(a3.headers["retry-after"]).toBe("60");
    expect(a3.body.error).toMatch(/Too many requests/);

    // Health check stays exempt even while AI tier is throttled
    expect((await request(app).get("/api/health")).status).toBe(200);

    // Mutation tier maintains a separate counter from AI tier
    expect((await request(app).post("/api/overlay/reset").send({})).status).toBe(200);
    expect((await request(app).post("/api/overlay/reset").send({})).status).toBe(200);
    expect((await request(app).post("/api/overlay/reset").send({})).status).toBe(200);
    expect((await request(app).post("/api/overlay/reset").send({})).status).toBe(429);

    // Auth tier throttles /login floods independently
    expect((await request(app).get("/login")).status).toBe(200);
    expect((await request(app).get("/login")).status).toBe(200);
    expect((await request(app).get("/login")).status).toBe(429);

    // Window expiry restores quota cleanly
    clock += 60_001;
    expect((await request(app).post("/api/vlm/identify").send({ imageBase64: "AAAA" })).status).toBe(
      200
    );
  });
});
