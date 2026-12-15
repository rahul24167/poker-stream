import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import request from "supertest";
import { afterEach, describe, expect, it } from "vitest";
import { createApp } from "../src/server/app.js";

function copyDefaultsInto(tmpTemplates: string): void {
  const src = path.join(process.cwd(), "templates", "default");
  const dst = path.join(tmpTemplates, "default");
  fs.cpSync(src, dst, { recursive: true });
}

function makeFakeStatic(root: string): string {
  const dir = path.join(root, "dist-client");
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, "index.html"), "<html><body>Dashboard</body></html>");
  fs.writeFileSync(path.join(dir, "overlay.html"), "<html><body>Overlay</body></html>");
  return dir;
}

describe("OAuth 2.0 Authentication & Tokenized OBS Access", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    for (const d of tempDirs) fs.rmSync(d, { recursive: true, force: true });
    tempDirs.length = 0;
  });

  it("enforces login across dashboard/APIs while keeping health, login, and tokenized OBS working", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-oauth-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);
    const staticDir = makeFakeStatic(tmp);

    let activeSubject = "sub_alice";
    let activeEmail = "alice@example.com";
    let activeName = "Alice";

    const app = createApp({
      templatesRoot: tmp,
      staticDir,
      vlmOptions: {
        env: {
          SESSION_SECRET: "test-session-secret-32-chars-minimum",
          GOOGLE_CLIENT_ID: "google-cid",
          GOOGLE_CLIENT_SECRET: "google-secret",
          GITHUB_CLIENT_ID: "gh-cid",
          GITHUB_CLIENT_SECRET: "gh-secret",
        },
        fetchFn: async (url, init) => {
          if (url === "https://oauth2.googleapis.com/token") {
            const body = String(init?.body ?? "");
            expect(body).toContain("code=auth-code-ok");
            expect(body).toContain("code_verifier=");
            return new Response(JSON.stringify({ access_token: "g-tok" }), { status: 200 });
          }
          if (url === "https://openidconnect.googleapis.com/v1/userinfo") {
            return new Response(
              JSON.stringify({
                sub: activeSubject,
                email: activeEmail,
                email_verified: true,
                name: activeName,
                picture: "https://example.com/a.png",
              }),
              { status: 200 }
            );
          }
          throw new Error(`Unexpected fetch URL: ${url}`);
        },
      },
    });

    // Unauthenticated gates
    const health = await request(app).get("/api/health");
    expect(health.status).toBe(200);
    expect(health.body.authEnabled).toBe(true);

    const loginPage = await request(app).get("/login");
    expect(loginPage.status).toBe(200);
    expect(loginPage.text).toContain("Continue with Google");
    expect(loginPage.text).toContain("Continue with GitHub");

    const rootRedir = await request(app).get("/");
    expect(rootRedir.status).toBe(302);
    expect(rootRedir.headers.location).toBe("/login");

    expect((await request(app).get("/api/auth/me")).status).toBe(401);
    expect((await request(app).get("/api/vlm/config")).status).toBe(401);
    expect((await request(app).get("/api/overlay/state")).status).toBe(401);
    expect((await request(app).get("/overlay")).status).toBe(401);

    // 1. Sign in Alice via Google OAuth PKCE flow
    const aliceAgent = request.agent(app);
    const loginStart = await aliceAgent.get("/auth/login/google");
    expect(loginStart.status).toBe(302);
    const authUrl = new URL(loginStart.headers.location);
    expect(authUrl.origin).toBe("https://accounts.google.com");
    const state = authUrl.searchParams.get("state") ?? "";
    expect(state.length).toBeGreaterThan(10);
    expect(authUrl.searchParams.get("code_challenge_method")).toBe("S256");

    // Reject forged state
    const badCb = await aliceAgent.get(`/auth/callback/google?code=x&state=wrong`);
    expect(badCb.status).toBe(302);
    expect(badCb.headers.location).toContain("/login?error=");

    // Valid callback completes login cleanly
    const loginStart2 = await aliceAgent.get("/auth/login/google");
    const state2 = new URL(loginStart2.headers.location).searchParams.get("state") ?? "";
    const cbRes = await aliceAgent.get(`/auth/callback/google?code=auth-code-ok&state=${state2}`);
    expect(cbRes.status).toBe(302);
    expect(cbRes.headers.location).toBe("/");

    const me = await aliceAgent.get("/api/auth/me");
    expect(me.status).toBe(200);
    expect(me.body.user.name).toBe("Alice");
    const aliceTable = me.body.user.defaultTableId as string;
    expect(aliceTable).toMatch(/^tbl_/);

    // Mint OBS token and publish cards for Alice
    const tokRes = await aliceAgent.get(`/api/overlay/token?table=${aliceTable}`);
    expect(tokRes.status).toBe(200);
    const obsToken = tokRes.body.obsToken as string;
    expect(obsToken.length).toBeGreaterThan(16);

    const pubRes = await aliceAgent.post("/api/overlay/publish").send({
      tableId: aliceTable,
      seatId: "seat_01",
      playerName: "Alice",
      cards: [{ rank: "K", suit: "spades", confidence: 0.95 }],
    });
    expect(pubRes.status).toBe(200);

    // Cookie-less OBS reads overlay HTML and state using obsToken
    expect((await request(app).get(`/overlay?table=${aliceTable}&obsToken=${obsToken}`)).status).toBe(
      200
    );
    expect((await request(app).get(`/overlay?table=${aliceTable}&obsToken=bad`)).status).toBe(401);

    const obsState = await request(app).get(
      `/api/overlay/state?table=${aliceTable}&obsToken=${obsToken}`
    );
    expect(obsState.status).toBe(200);
    expect(obsState.body.displayed.seats[0].cards[0]).toMatchObject({ rank: "K", suit: "spades" });

    // 2. Sign in Bob and verify cross-tenant table protection (403)
    activeSubject = "sub_bob";
    activeEmail = "bob@example.com";
    activeName = "Bob";
    const bobAgent = request.agent(app);
    const bobStart = await bobAgent.get("/auth/login/google");
    const bobState = new URL(bobStart.headers.location).searchParams.get("state") ?? "";
    await bobAgent.get(`/auth/callback/google?code=auth-code-ok&state=${bobState}`);

    const hijackRes = await bobAgent.post("/api/overlay/publish").send({
      tableId: aliceTable,
      cards: [{ rank: "2", suit: "clubs", confidence: 0.9 }],
    });
    expect(hijackRes.status).toBe(403);

    // Sign out clears session cookie
    await aliceAgent.post("/auth/logout");
    expect((await aliceAgent.get("/api/auth/me")).status).toBe(401);
  });

  it("enforces GitHub OAuth allowlists cleanly when configured", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "poker-gh-oauth-"));
    tempDirs.push(tmp);
    copyDefaultsInto(tmp);

    let loginName = "stranger";
    let loginEmail = "stranger@example.com";

    const app = createApp({
      templatesRoot: tmp,
      staticDir: path.join(tmp, "missing"),
      vlmOptions: {
        env: {
          SESSION_SECRET: "gh-allowlist-test-secret",
          GITHUB_CLIENT_ID: "gh-cid",
          GITHUB_CLIENT_SECRET: "gh-sec",
          ALLOWED_GITHUB_USERS: "rahul24167",
        },
        fetchFn: async (url) => {
          if (url === "https://github.com/login/oauth/access_token") {
            return new Response(JSON.stringify({ access_token: "gh-tok" }), { status: 200 });
          }
          if (url === "https://api.github.com/user") {
            return new Response(
              JSON.stringify({ id: 99, login: loginName, name: loginName }),
              { status: 200 }
            );
          }
          if (url === "https://api.github.com/user/emails") {
            return new Response(
              JSON.stringify([{ email: loginEmail, primary: true, verified: true }]),
              { status: 200 }
            );
          }
          throw new Error(`Unexpected URL: ${url}`);
        },
      },
    });

    const agent = request.agent(app);
    const s1 = new URL((await agent.get("/auth/login/github")).headers.location).searchParams.get(
      "state"
    );
    const denied = await agent.get(`/auth/callback/github?code=ok&state=${s1}`);
    expect(denied.status).toBe(302);
    expect(denied.headers.location).toContain("error=");
    expect((await agent.get("/api/auth/me")).status).toBe(401);

    loginName = "rahul24167";
    loginEmail = "rahul24167@gmail.com";
    const s2 = new URL((await agent.get("/auth/login/github")).headers.location).searchParams.get(
      "state"
    );
    const allowed = await agent.get(`/auth/callback/github?code=ok&state=${s2}`);
    expect(allowed.status).toBe(302);
    expect(allowed.headers.location).toBe("/");

    const me = await agent.get("/api/auth/me");
    expect(me.status).toBe(200);
    expect(me.body.user.provider).toBe("github");
    expect(me.body.user.email).toBe("rahul24167@gmail.com");
  });
});
