import crypto from "node:crypto";
import type { Request, Response } from "express";
import type { FetchLike } from "../vlm/clientCore.js";

export type OAuthProviderId = "google" | "github";

export interface OAuthSessionUser {
  id: string;
  provider: OAuthProviderId;
  name: string;
  email?: string;
  avatarUrl?: string;
  defaultTableId: string;
}

export interface AuthManagerOptions {
  env?: NodeJS.ProcessEnv;
  fetchFn?: FetchLike;
  nowFn?: () => number;
}

interface SignedSessionPayload {
  user: OAuthSessionUser;
  iat: number;
  exp: number;
}

interface OAuthTxPayload {
  provider: OAuthProviderId;
  state: string;
  codeVerifier: string;
  returnTo: string;
  exp: number;
}

const SESSION_COOKIE = "poker_session";
const OAUTH_TX_COOKIE = "poker_oauth_tx";
const SESSION_TTL_SEC = 7 * 24 * 60 * 60;
const OAUTH_TX_TTL_SEC = 10 * 60;

function timingSafeEqualStr(a: string, b: string): boolean {
  const bufA = Buffer.from(a, "utf8");
  const bufB = Buffer.from(b, "utf8");
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

function parseCookies(cookieHeader: string | undefined): Record<string, string> {
  const out: Record<string, string> = {};
  if (!cookieHeader) return out;
  for (const part of cookieHeader.split(";")) {
    const eq = part.indexOf("=");
    if (eq <= 0) continue;
    const key = part.slice(0, eq).trim();
    const val = part.slice(eq + 1).trim();
    if (!key) continue;
    try {
      out[key] = decodeURIComponent(val);
    } catch {
      out[key] = val;
    }
  }
  return out;
}

function isHttpsRequest(req: Request): boolean {
  const fwd = String(req.get("x-forwarded-proto") ?? "")
    .split(",")[0]
    .trim()
    .toLowerCase();
  return req.secure || fwd === "https";
}

function sanitizeReturnTo(raw: unknown): string {
  if (typeof raw !== "string") return "/";
  const trimmed = raw.trim();
  if (!trimmed.startsWith("/") || trimmed.startsWith("//") || trimmed.startsWith("/\\")) {
    return "/";
  }
  return trimmed;
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function parseCsvSet(raw: string | undefined): Set<string> {
  const set = new Set<string>();
  if (!raw) return set;
  for (const part of raw.split(",")) {
    const item = part.trim().toLowerCase();
    if (item) set.add(item);
  }
  return set;
}

export class OAuthAuthManager {
  private readonly env: NodeJS.ProcessEnv;
  private readonly fetchFn: FetchLike;
  private readonly nowFn: () => number;
  private readonly secret: Buffer;

  private readonly googleClientId: string;
  private readonly googleClientSecret: string;
  private readonly githubClientId: string;
  private readonly githubClientSecret: string;
  private readonly allowedEmails: Set<string>;
  private readonly allowedGithubUsers: Set<string>;
  private readonly forceRequired: boolean;

  constructor(options: AuthManagerOptions = {}) {
    this.env = options.env ?? process.env;
    this.fetchFn = options.fetchFn ?? globalThis.fetch;
    this.nowFn = options.nowFn ?? (() => Date.now());

    this.googleClientId = this.env.GOOGLE_CLIENT_ID?.trim() ?? "";
    this.googleClientSecret = this.env.GOOGLE_CLIENT_SECRET?.trim() ?? "";
    this.githubClientId = this.env.GITHUB_CLIENT_ID?.trim() ?? "";
    this.githubClientSecret = this.env.GITHUB_CLIENT_SECRET?.trim() ?? "";
    this.allowedEmails = parseCsvSet(this.env.ALLOWED_EMAILS);
    this.allowedGithubUsers = parseCsvSet(this.env.ALLOWED_GITHUB_USERS);
    this.forceRequired = this.env.REQUIRE_AUTH === "true";

    const configuredSecret = this.env.SESSION_SECRET?.trim();
    if (configuredSecret) {
      this.secret = crypto.createHash("sha256").update(configuredSecret).digest();
    } else {
      this.secret = crypto.randomBytes(32);
    }
  }

  public enabledProviders(): Record<OAuthProviderId, boolean> {
    return {
      google: Boolean(this.googleClientId && this.googleClientSecret),
      github: Boolean(this.githubClientId && this.githubClientSecret),
    };
  }

  public isEnabled(): boolean {
    const p = this.enabledProviders();
    return this.forceRequired || p.google || p.github;
  }

  public normalizeTableId(raw: unknown): string {
    if (typeof raw !== "string") return "default";
    const cleaned = raw
      .trim()
      .replace(/[^a-zA-Z0-9_-]/g, "")
      .slice(0, 48);
    if (!cleaned || cleaned === "table_01") return "default";
    return cleaned;
  }

  public signPayload(data: unknown): string {
    const body = Buffer.from(JSON.stringify(data), "utf8").toString("base64url");
    const sig = crypto.createHmac("sha256", this.secret).update(body).digest("base64url");
    return `${body}.${sig}`;
  }

  public verifyPayload<T>(token: string | undefined): T | null {
    if (!token || typeof token !== "string") return null;
    const dot = token.indexOf(".");
    if (dot <= 0) return null;
    const body = token.slice(0, dot);
    const sig = token.slice(dot + 1);
    const expected = crypto.createHmac("sha256", this.secret).update(body).digest("base64url");
    if (!timingSafeEqualStr(sig, expected)) return null;
    try {
      const parsed = JSON.parse(Buffer.from(body, "base64url").toString("utf8")) as T & {
        exp?: number;
      };
      const nowSec = Math.floor(this.nowFn() / 1000);
      if (typeof parsed.exp === "number" && parsed.exp < nowSec) {
        return null;
      }
      return parsed;
    } catch {
      return null;
    }
  }

  public deriveUserDefaultTableId(userId: string): string {
    const digest = crypto.createHmac("sha256", this.secret).update(`table:${userId}`).digest("hex");
    return `tbl_${digest.slice(0, 10)}`;
  }

  public deriveUserTablePrefix(userId: string): string {
    const digest = crypto.createHmac("sha256", this.secret).update(`prefix:${userId}`).digest("hex");
    return `tbl_${digest.slice(0, 6)}`;
  }

  public signObsToken(tableId: string): string {
    const normalized = this.normalizeTableId(tableId);
    return crypto
      .createHmac("sha256", this.secret)
      .update(`obs:${normalized}`)
      .digest("base64url")
      .slice(0, 32);
  }

  public verifyObsToken(tableId: string, token: unknown): boolean {
    if (typeof token !== "string" || !token.trim()) return false;
    const expected = this.signObsToken(tableId);
    return timingSafeEqualStr(token.trim(), expected);
  }

  public getSessionUser(req: Request): OAuthSessionUser | null {
    if (!this.isEnabled()) return null;
    const cookies = parseCookies(req.headers.cookie);
    const payload = this.verifyPayload<SignedSessionPayload>(cookies[SESSION_COOKIE]);
    return payload?.user ?? null;
  }

  private setCookie(
    res: Response,
    req: Request,
    name: string,
    value: string,
    maxAgeSec: number
  ): void {
    const parts = [
      `${name}=${encodeURIComponent(value)}`,
      "Path=/",
      "HttpOnly",
      "SameSite=Lax",
      `Max-Age=${maxAgeSec}`,
    ];
    if (isHttpsRequest(req)) {
      parts.push("Secure");
    }
    res.append("Set-Cookie", parts.join("; "));
  }

  public clearCookie(res: Response, req: Request, name: string): void {
    const parts = [`${name}=`, "Path=/", "HttpOnly", "SameSite=Lax", "Max-Age=0"];
    if (isHttpsRequest(req)) {
      parts.push("Secure");
    }
    res.append("Set-Cookie", parts.join("; "));
  }

  public setSessionCookie(res: Response, req: Request, user: OAuthSessionUser): void {
    const nowSec = Math.floor(this.nowFn() / 1000);
    const token = this.signPayload({
      user,
      iat: nowSec,
      exp: nowSec + SESSION_TTL_SEC,
    } satisfies SignedSessionPayload);
    this.setCookie(res, req, SESSION_COOKIE, token, SESSION_TTL_SEC);
  }

  public clearSessionCookie(res: Response, req: Request): void {
    this.clearCookie(res, req, SESSION_COOKIE);
  }

  public getPublicBaseUrl(req: Request): string {
    const envBase = this.env.PUBLIC_BASE_URL?.trim();
    if (envBase) return envBase.replace(/\/+$/, "");
    const proto = isHttpsRequest(req) ? "https" : "http";
    const host = req.get("x-forwarded-host") || req.get("host") || "localhost:3000";
    return `${proto}://${host}`;
  }

  public startLogin(provider: OAuthProviderId, req: Request, res: Response): void {
    const enabled = this.enabledProviders();
    if (!enabled[provider]) {
      res.redirect(`/login?error=${encodeURIComponent(`${provider} OAuth is not configured`)}`);
      return;
    }

    const state = crypto.randomBytes(24).toString("base64url");
    const codeVerifier = crypto.randomBytes(32).toString("base64url");
    const codeChallenge = crypto.createHash("sha256").update(codeVerifier).digest("base64url");
    const returnTo = sanitizeReturnTo(req.query.returnTo);
    const nowSec = Math.floor(this.nowFn() / 1000);

    const txToken = this.signPayload({
      provider,
      state,
      codeVerifier,
      returnTo,
      exp: nowSec + OAUTH_TX_TTL_SEC,
    } satisfies OAuthTxPayload);
    this.setCookie(res, req, OAUTH_TX_COOKIE, txToken, OAUTH_TX_TTL_SEC);

    const callbackUrl = `${this.getPublicBaseUrl(req)}/auth/callback/${provider}`;
    if (provider === "google") {
      const url = new URL("https://accounts.google.com/o/oauth2/v2/auth");
      url.searchParams.set("client_id", this.googleClientId);
      url.searchParams.set("redirect_uri", callbackUrl);
      url.searchParams.set("response_type", "code");
      url.searchParams.set("scope", "openid email profile");
      url.searchParams.set("state", state);
      url.searchParams.set("code_challenge", codeChallenge);
      url.searchParams.set("code_challenge_method", "S256");
      url.searchParams.set("prompt", "select_account");
      res.redirect(url.toString());
      return;
    }

    const url = new URL("https://github.com/login/oauth/authorize");
    url.searchParams.set("client_id", this.githubClientId);
    url.searchParams.set("redirect_uri", callbackUrl);
    url.searchParams.set("scope", "read:user user:email");
    url.searchParams.set("state", state);
    url.searchParams.set("code_challenge", codeChallenge);
    url.searchParams.set("code_challenge_method", "S256");
    res.redirect(url.toString());
  }

  public async handleCallback(provider: OAuthProviderId, req: Request, res: Response): Promise<void> {
    const cookies = parseCookies(req.headers.cookie);
    const tx = this.verifyPayload<OAuthTxPayload>(cookies[OAUTH_TX_COOKIE]);
    this.clearCookie(res, req, OAUTH_TX_COOKIE);

    const providerErr = typeof req.query.error === "string" ? req.query.error : "";
    if (providerErr) {
      res.redirect(`/login?error=${encodeURIComponent(`OAuth error: ${providerErr}`)}`);
      return;
    }

    const code = typeof req.query.code === "string" ? req.query.code : "";
    const state = typeof req.query.state === "string" ? req.query.state : "";

    if (!tx || tx.provider !== provider || !code || !state || !timingSafeEqualStr(tx.state, state)) {
      res.redirect("/login?error=Invalid+or+expired+OAuth+state.+Please+try+again.");
      return;
    }

    const callbackUrl = `${this.getPublicBaseUrl(req)}/auth/callback/${provider}`;

    try {
      const profile =
        provider === "google"
          ? await this.exchangeGoogle(code, tx.codeVerifier, callbackUrl)
          : await this.exchangeGitHub(code, tx.codeVerifier, callbackUrl);

      if (!this.isUserAllowed(provider, profile.email, profile.githubLogin)) {
        res.redirect("/login?error=Your+account+is+not+on+the+allowed+access+list.");
        return;
      }

      const user: OAuthSessionUser = {
        id: profile.id,
        provider,
        name: profile.name,
        ...(profile.email ? { email: profile.email } : {}),
        ...(profile.avatarUrl ? { avatarUrl: profile.avatarUrl } : {}),
        defaultTableId: this.deriveUserDefaultTableId(profile.id),
      };

      this.setSessionCookie(res, req, user);
      res.redirect(sanitizeReturnTo(tx.returnTo));
    } catch (err) {
      const msg = err instanceof Error ? err.message : "OAuth sign-in failed";
      res.redirect(`/login?error=${encodeURIComponent(msg)}`);
    }
  }

  private isUserAllowed(
    provider: OAuthProviderId,
    email?: string,
    githubLogin?: string
  ): boolean {
    const emailListActive = this.allowedEmails.size > 0;
    const ghListActive = this.allowedGithubUsers.size > 0;
    if (!emailListActive && !ghListActive) return true;

    const emailOk = Boolean(email && this.allowedEmails.has(email.toLowerCase()));
    const ghOk = Boolean(
      provider === "github" && githubLogin && this.allowedGithubUsers.has(githubLogin.toLowerCase())
    );
    return emailOk || ghOk;
  }

  private async exchangeGoogle(
    code: string,
    codeVerifier: string,
    redirectUri: string
  ): Promise<{ id: string; name: string; email?: string; avatarUrl?: string; githubLogin?: string }> {
    const tokenRes = await this.fetchFn("https://oauth2.googleapis.com/token", {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        client_id: this.googleClientId,
        client_secret: this.googleClientSecret,
        code,
        code_verifier: codeVerifier,
        grant_type: "authorization_code",
        redirect_uri: redirectUri,
      }).toString(),
    });
    if (!tokenRes.ok) {
      throw new Error(`Google token exchange failed (HTTP ${tokenRes.status})`);
    }
    const tokenJson = (await tokenRes.json()) as { access_token?: string };
    if (!tokenJson.access_token) {
      throw new Error("Google returned no access token");
    }

    const userRes = await this.fetchFn("https://openidconnect.googleapis.com/v1/userinfo", {
      headers: { Authorization: `Bearer ${tokenJson.access_token}` },
    });
    if (!userRes.ok) {
      throw new Error(`Google profile lookup failed (HTTP ${userRes.status})`);
    }
    const u = (await userRes.json()) as {
      sub?: string;
      email?: string;
      email_verified?: boolean;
      name?: string;
      picture?: string;
    };
    if (!u.sub) {
      throw new Error("Google profile missing subject ID");
    }
    if (u.email && u.email_verified === false) {
      throw new Error("Google account email is not verified");
    }
    return {
      id: `google:${u.sub}`,
      name: u.name?.trim() || u.email?.trim() || "Google User",
      email: u.email?.trim(),
      avatarUrl: u.picture?.trim(),
    };
  }

  private async exchangeGitHub(
    code: string,
    codeVerifier: string,
    redirectUri: string
  ): Promise<{ id: string; name: string; email?: string; avatarUrl?: string; githubLogin?: string }> {
    const tokenRes = await this.fetchFn("https://github.com/login/oauth/access_token", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({
        client_id: this.githubClientId,
        client_secret: this.githubClientSecret,
        code,
        code_verifier: codeVerifier,
        redirect_uri: redirectUri,
      }),
    });
    if (!tokenRes.ok) {
      throw new Error(`GitHub token exchange failed (HTTP ${tokenRes.status})`);
    }
    const tokenJson = (await tokenRes.json()) as { access_token?: string; error?: string };
    if (!tokenJson.access_token) {
      throw new Error(tokenJson.error || "GitHub returned no access token");
    }

    const headers = {
      Authorization: `Bearer ${tokenJson.access_token}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "poker-stream-oauth",
    };

    const userRes = await this.fetchFn("https://api.github.com/user", { headers });
    if (!userRes.ok) {
      throw new Error(`GitHub profile lookup failed (HTTP ${userRes.status})`);
    }
    const u = (await userRes.json()) as {
      id?: number | string;
      login?: string;
      name?: string;
      avatar_url?: string;
      email?: string | null;
    };
    if (!u.id || !u.login) {
      throw new Error("GitHub profile missing user ID or login");
    }

    let email = u.email?.trim() || undefined;
    try {
      const emailsRes = await this.fetchFn("https://api.github.com/user/emails", { headers });
      if (emailsRes.ok) {
        const list = (await emailsRes.json()) as Array<{
          email?: string;
          primary?: boolean;
          verified?: boolean;
        }>;
        const primaryVerified = list.find((e) => e.verified && e.primary && e.email);
        const anyVerified = list.find((e) => e.verified && e.email);
        email = primaryVerified?.email || anyVerified?.email || email;
      }
    } catch {
      // Fallback to public profile email when emails endpoint is unavailable
    }

    return {
      id: `github:${String(u.id)}`,
      name: u.name?.trim() || u.login,
      email,
      avatarUrl: u.avatar_url?.trim(),
      githubLogin: u.login,
    };
  }

  public renderLoginPage(req: Request): string {
    const enabled = this.enabledProviders();
    const errorMsg = typeof req.query.error === "string" ? req.query.error.trim() : "";
    const returnTo = sanitizeReturnTo(req.query.returnTo);
    const rtQuery = returnTo !== "/" ? `?returnTo=${encodeURIComponent(returnTo)}` : "";

    const googleBtn = enabled.google
      ? `<a class="oauth-btn google" href="/auth/login/google${rtQuery}">
           <span>Continue with Google</span>
         </a>`
      : "";
    const githubBtn = enabled.github
      ? `<a class="oauth-btn github" href="/auth/login/github${rtQuery}">
           <span>Continue with GitHub</span>
         </a>`
      : "";

    const emptyNotice =
      !enabled.google && !enabled.github
        ? `<div class="notice warn">No OAuth providers configured yet. Set <code>GOOGLE_CLIENT_ID</code>/<code>GOOGLE_CLIENT_SECRET</code> or <code>GITHUB_CLIENT_ID</code>/<code>GITHUB_CLIENT_SECRET</code> in your server environment.</div>`
        : "";

    const errBanner = errorMsg ? `<div class="notice error">${escapeHtml(errorMsg)}</div>` : "";

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sign In — Poker Stream</title>
  <style>
    :root { color-scheme: dark; }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      background: radial-gradient(circle at top, #172034 0%, #0b0f17 65%);
      color: #e6edf3;
      font-family: Inter, system-ui, -apple-system, sans-serif;
      padding: 20px;
    }
    .card {
      width: 100%;
      max-width: 420px;
      background: #131a26;
      border: 1px solid #263142;
      border-radius: 14px;
      padding: 28px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55);
    }
    .badge {
      display: inline-block;
      background: #2563eb;
      color: #fff;
      font-size: 11px;
      font-weight: 700;
      padding: 3px 8px;
      border-radius: 6px;
      margin-bottom: 10px;
    }
    h1 { margin: 0 0 8px; font-size: 22px; }
    p { margin: 0 0 20px; color: #94a3b8; font-size: 14px; line-height: 1.5; }
    .btns { display: flex; flex-direction: column; gap: 10px; }
    .oauth-btn {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 10px;
      padding: 11px 16px;
      border-radius: 8px;
      text-decoration: none;
      font-weight: 600;
      font-size: 14px;
      transition: filter 120ms ease;
    }
    .oauth-btn:hover { filter: brightness(1.08); }
    .oauth-btn.google { background: #ffffff; color: #111827; }
    .oauth-btn.github { background: #24292f; color: #f8fafc; border: 1px solid #3f4854; }
    .notice {
      margin-bottom: 14px;
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 13px;
      line-height: 1.4;
    }
    .notice.error { background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.45); color: #fca5a5; }
    .notice.warn { background: rgba(245, 158, 11, 0.14); border: 1px solid rgba(245, 158, 11, 0.45); color: #fcd34d; }
    .foot { margin-top: 18px; font-size: 12px; color: #64748b; }
  </style>
</head>
<body>
  <div class="card">
    <span class="badge">LIVE · OAUTH</span>
    <h1>Sign in to Poker Stream</h1>
    <p>Sign in with Google or GitHub to access your camera capture studio, private table room, and tokenized OBS Browser Source overlay.</p>
    ${errBanner}
    ${emptyNotice}
    <div class="btns">
      ${googleBtn}
      ${githubBtn}
    </div>
    <p class="foot">API keys &amp; local camera feeds stay strictly on your device; OBS connects via a private signed overlay token.</p>
  </div>
</body>
</html>`;
  }
}
