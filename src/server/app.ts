import fs from "node:fs";
import path from "node:path";
import express, { type Express, type Request, type Response } from "express";
import { createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import type { Suit } from "../cv/types.js";
import { OAuthAuthManager, type OAuthSessionUser } from "./auth.js";
import { decodeImageBuffer } from "./imageIo.js";
import { OverlayHub, sanitizeOverlayCards } from "./overlayHub.js";
import { InMemoryRateLimiter, parsePositiveIntEnv } from "./rateLimit.js";
import { DiskTemplateStore } from "./templateStore.js";
import { getVlmConfigSummary, identifyCardsWithVlm, type VlmClientOptions } from "./vlmClient.js";

const SUIT_SHORT_CODE: Record<Suit, string> = {
  spades: "S",
  hearts: "H",
  diamonds: "D",
  clubs: "C",
};

function sendVlmError(res: Response, err: unknown, fallback: string): void {
  const message = err instanceof Error ? err.message : fallback;
  const isTimeout =
    (err instanceof Error && err.name === "TimeoutError") ||
    message.toLowerCase().includes("timed out");
  const isUpstream =
    message.includes("API HTTP") ||
    message.includes("returned empty") ||
    message.includes("invalid JSON") ||
    message.includes("fetch") ||
    message.includes("ECONNREFUSED");
  res.status(isTimeout ? 504 : isUpstream ? 502 : 400).json({ error: message });
}

export interface AppRateLimitOptions {
  disabled?: boolean;
  nowFn?: () => number;
  authWindowMs?: number;
  authMax?: number;
  aiWindowMs?: number;
  aiMax?: number;
  mutationWindowMs?: number;
  mutationMax?: number;
  readWindowMs?: number;
  readMax?: number;
  streamWindowMs?: number;
  streamMax?: number;
}

export interface AppOptions {
  templatesRoot?: string;
  staticDir?: string;
  vlmOptions?: VlmClientOptions;
  overlayHub?: OverlayHub;
  authManager?: OAuthAuthManager;
  rateLimits?: AppRateLimitOptions;
}

export function createApp(options: AppOptions = {}): Express {
  const projectRoot = process.cwd();
  const templatesRoot = options.templatesRoot ?? path.join(projectRoot, "templates");
  const staticDir = options.staticDir ?? path.join(projectRoot, "dist", "client");

  const cfg = createDefaultConfig();
  const store = new DiskTemplateStore(templatesRoot);
  const library = new TemplateLibrary(cfg.recognizer, store.loadPayload());
  const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
  const auth =
    options.authManager ??
    new OAuthAuthManager({
      env: options.vlmOptions?.env,
      fetchFn: options.vlmOptions?.fetchFn,
    });
  const primaryOverlayHub = options.overlayHub ?? new OverlayHub();
  const tableHubs = new Map<string, OverlayHub>([["default", primaryOverlayHub]]);
  const tableOwners = new Map<string, string>();
  const getOverlayHub = (rawTableId?: unknown): OverlayHub => {
    const key = auth.normalizeTableId(rawTableId);
    let hub = tableHubs.get(key);
    if (!hub) {
      hub = new OverlayHub();
      tableHubs.set(key, hub);
    }
    return hub;
  };
  const requireApiUser = (req: Request, res: Response): OAuthSessionUser | null | false => {
    if (!auth.isEnabled()) return null;
    const user = auth.getSessionUser(req);
    if (!user) {
      res.status(401).json({ error: "Authentication required", authEnabled: true, loginUrl: "/login" });
      return false;
    }
    return user;
  };
  const authorizeTableMutation = (
    req: Request,
    res: Response,
    rawTableId?: unknown
  ): { key: string; user: OAuthSessionUser | null } | null => {
    const user = requireApiUser(req, res);
    if (user === false) return null;
    let key = auth.normalizeTableId(rawTableId);
    if (user) {
      if (key === "default") {
        key = user.defaultTableId;
      }
      const existingOwner = tableOwners.get(key);
      if (existingOwner && existingOwner !== user.id) {
        res.status(403).json({ error: "This table ID belongs to another account" });
        return null;
      }
      tableOwners.set(key, user.id);
    }
    return { key, user };
  };
  const authorizeOverlayRead = (
    req: Request,
    res: Response,
    asHtml = false
  ): { key: string } | null => {
    const rawTable = req.query.table;
    if (!auth.isEnabled()) {
      return { key: auth.normalizeTableId(rawTable) };
    }
    const requestedKey = auth.normalizeTableId(rawTable);
    const obsToken = typeof req.query.obsToken === "string" ? req.query.obsToken : "";
    if (typeof rawTable === "string" && rawTable.trim() && obsToken && auth.verifyObsToken(requestedKey, obsToken)) {
      return { key: requestedKey };
    }
    const user = auth.getSessionUser(req);
    if (user) {
      const effectiveKey = requestedKey === "default" ? user.defaultTableId : requestedKey;
      const existingOwner = tableOwners.get(effectiveKey);
      if (!existingOwner || existingOwner === user.id) {
        return { key: effectiveKey };
      }
      if (asHtml) {
        res.status(403).send("This table belongs to another account.");
      } else {
        res.status(403).json({ error: "This table belongs to another account" });
      }
      return null;
    }
    if (asHtml) {
      res
        .status(401)
        .send(
          `<!doctype html><html><body style="background:#0b0f17;color:#e6edf3;font-family:sans-serif;display:grid;place-items:center;min-height:100vh;margin:0"><div style="padding:24px;border:1px solid #263142;border-radius:10px;background:#131a26">Invalid or missing OBS overlay token. Copy the full OBS URL from your authenticated dashboard.</div></body></html>`
        );
    } else {
      res.status(401).json({ error: "Valid OAuth session or obsToken required", loginUrl: "/login" });
    }
    return null;
  };
  const recentRecognitionEvents: Array<Record<string, unknown>> = [];

  const app = express();
  app.set("trust proxy", 1);
  app.use(express.json({ limit: "15mb" }));

  const env = options.vlmOptions?.env ?? process.env;
  const rlOpts = options.rateLimits ?? {};
  const rlDisabled = rlOpts.disabled ?? env.RATE_LIMIT_ENABLED === "false";
  const rlNow = rlOpts.nowFn;
  const ipKey = (req: Request) => req.ip || req.socket.remoteAddress || "unknown";
  const userOrIpKey = (req: Request) => auth.getSessionUser(req)?.id ?? ipKey(req);

  const authLimiter = new InMemoryRateLimiter({
    name: "auth",
    windowMs: rlOpts.authWindowMs ?? 15 * 60_000,
    max: rlOpts.authMax ?? parsePositiveIntEnv(env.RATE_LIMIT_AUTH_MAX, 30),
    keyFn: ipKey,
    nowFn: rlNow,
    disabled: rlDisabled,
  }).middleware();

  const aiLimiter = new InMemoryRateLimiter({
    name: "ai",
    windowMs: rlOpts.aiWindowMs ?? 60_000,
    max: rlOpts.aiMax ?? parsePositiveIntEnv(env.RATE_LIMIT_AI_MAX, 60),
    keyFn: userOrIpKey,
    nowFn: rlNow,
    disabled: rlDisabled,
  }).middleware();

  const mutationLimiter = new InMemoryRateLimiter({
    name: "mutation",
    windowMs: rlOpts.mutationWindowMs ?? 60_000,
    max: rlOpts.mutationMax ?? parsePositiveIntEnv(env.RATE_LIMIT_MUTATION_MAX, 120),
    keyFn: userOrIpKey,
    nowFn: rlNow,
    disabled: rlDisabled,
  }).middleware();

  const readLimiter = new InMemoryRateLimiter({
    name: "read",
    windowMs: rlOpts.readWindowMs ?? 60_000,
    max: rlOpts.readMax ?? parsePositiveIntEnv(env.RATE_LIMIT_READ_MAX, 300),
    keyFn: userOrIpKey,
    nowFn: rlNow,
    disabled: rlDisabled,
  }).middleware();

  const streamLimiter = new InMemoryRateLimiter({
    name: "stream",
    windowMs: rlOpts.streamWindowMs ?? 60_000,
    max: rlOpts.streamMax ?? parsePositiveIntEnv(env.RATE_LIMIT_STREAM_MAX, 60),
    keyFn: ipKey,
    nowFn: rlNow,
    disabled: rlDisabled,
  }).middleware();

  app.get("/login", authLimiter, (req, res) => {
    if (auth.isEnabled() && auth.getSessionUser(req)) {
      res.redirect("/");
      return;
    }
    res.type("html").send(auth.renderLoginPage(req));
  });

  app.get("/auth/login/google", authLimiter, (req, res) => {
    auth.startLogin("google", req, res);
  });

  app.get("/auth/login/github", authLimiter, (req, res) => {
    auth.startLogin("github", req, res);
  });

  app.get("/auth/callback/google", authLimiter, (req, res) => {
    void auth.handleCallback("google", req, res);
  });

  app.get("/auth/callback/github", authLimiter, (req, res) => {
    void auth.handleCallback("github", req, res);
  });

  app.post("/auth/logout", authLimiter, (req, res) => {
    auth.clearSessionCookie(res, req);
    res.json({ ok: true });
  });

  app.get("/api/auth/me", readLimiter, (req, res) => {
    const enabled = auth.isEnabled();
    if (!enabled) {
      res.json({ authEnabled: false, user: null, providers: auth.enabledProviders() });
      return;
    }
    const user = auth.getSessionUser(req);
    if (!user) {
      res.status(401).json({ error: "Authentication required", authEnabled: true, loginUrl: "/login" });
      return;
    }
    res.json({ authEnabled: true, user, providers: auth.enabledProviders() });
  });

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      version: "0.1.0",
      authEnabled: auth.isEnabled(),
      templates: {
        calibratedRanks: library.calibratedRanks,
        calibratedSuits: library.calibratedSuits,
      },
      vlm: {
        defaultProvider: getVlmConfigSummary(options.vlmOptions?.env).defaultProvider,
      },
    });
  });

  app.get("/api/vlm/config", readLimiter, (req, res) => {
    if (requireApiUser(req, res) === false) return;
    res.json(getVlmConfigSummary(options.vlmOptions?.env));
  });

  app.post("/api/vlm/identify", aiLimiter, async (req, res) => {
    const authCtx = authorizeTableMutation(req, res, req.body?.tableId ?? req.query.table);
    if (!authCtx) return;
    const controller = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) {
        controller.abort();
      }
    };
    res.on("close", onClose);

    try {
      const {
        imageBase64,
        provider,
        model,
        baseUrl,
        apiKey,
        maxCards,
        hint,
        publishToOverlay,
        tableId,
      } = req.body ?? {};
      if (apiKey !== undefined && String(apiKey).trim().length > 0) {
        res.status(400).json({
          error:
            "BYOK policy: API keys must remain in your browser and cannot be sent to the backend.",
        });
        return;
      }
      if (typeof imageBase64 !== "string" || imageBase64.trim().length === 0) {
        res.status(400).json({ error: "Expected { imageBase64 } in request body" });
        return;
      }

      const result = await identifyCardsWithVlm(
        {
          imageBase64,
          provider,
          model,
          baseUrl,
          maxCards: typeof maxCards === "number" ? maxCards : undefined,
          hint: typeof hint === "string" ? hint : undefined,
        },
        {
          ...options.vlmOptions,
          signal: options.vlmOptions?.signal
            ? AbortSignal.any([options.vlmOptions.signal, controller.signal])
            : controller.signal,
        }
      );

      if (publishToOverlay === true) {
        const hub = getOverlayHub(authCtx.key);
        if (result.cards.length > 0) {
          hub.publishCards(result.cards);
        } else {
          hub.resetHand();
        }
      }

      res.json(result);
    } catch (err) {
      if (res.writableEnded || controller.signal.aborted) {
        return;
      }
      sendVlmError(res, err, "VLM identification failed");
    } finally {
      res.off("close", onClose);
    }
  });

  app.get("/api/recognition/events", readLimiter, (req, res) => {
    const user = requireApiUser(req, res);
    if (user === false) return;
    const filterTable = typeof req.query.table === "string" ? req.query.table.trim() : "";
    const filtered = recentRecognitionEvents.filter((evt) => {
      if (user && evt.owner_id !== user.id) return false;
      if (filterTable && evt.table_id !== filterTable) return false;
      return true;
    });
    res.json(filtered);
  });

  app.post("/api/recognition/events", aiLimiter, async (req, res) => {
    const authCtx = authorizeTableMutation(
      req,
      res,
      req.body?.table_id ?? req.body?.tableId ?? req.query.table
    );
    if (!authCtx) return;
    const controller = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) {
        controller.abort();
      }
    };
    res.on("close", onClose);

    try {
      const {
        event_id,
        table_id,
        seat_id,
        camera_id,
        timestamp,
        image,
        provider,
        model,
        baseUrl,
        apiKey,
        maxCards,
        playerName,
        publishToOverlay,
      } = req.body ?? {};

      if (apiKey !== undefined && String(apiKey).trim().length > 0) {
        res.status(400).json({
          error:
            "BYOK policy: API keys must remain in your browser and cannot be sent to the backend.",
        });
        return;
      }

      if (typeof image !== "string" || image.trim().length === 0) {
        res.status(400).json({ error: "Expected { event_id, image } in request body" });
        return;
      }

      const eventId =
        typeof event_id === "string" && event_id.trim() ? event_id.trim() : `evt_${Date.now()}`;

      const result = await identifyCardsWithVlm(
        {
          imageBase64: image,
          provider,
          model,
          baseUrl,
          maxCards: typeof maxCards === "number" ? maxCards : 2,
        },
        {
          ...options.vlmOptions,
          signal: options.vlmOptions?.signal
            ? AbortSignal.any([options.vlmOptions.signal, controller.signal])
            : controller.signal,
        }
      );

      const formattedCards = result.cards.map((c) => `${c.rank}${SUIT_SHORT_CODE[c.suit]}`);
      const cardString = formattedCards.length > 0 ? formattedCards.join(" ") : null;
      const topConfidence =
        result.cards.length > 0
          ? Number(Math.max(...result.cards.map((c) => c.confidence)).toFixed(4))
          : 0;

      const resolvedSeatId =
        typeof seat_id === "string" && seat_id.trim() ? seat_id.trim() : "seat_01";
      const resolvedCameraId =
        typeof camera_id === "string" && camera_id.trim() ? camera_id.trim() : "camera_01";
      const resolvedPlayerName =
        typeof playerName === "string" && playerName.trim()
          ? playerName.trim()
          : resolvedSeatId;

      if (publishToOverlay === true && result.cards.length > 0) {
        const hub = getOverlayHub(authCtx.key);
        hub.publishSeatCards({
          seatId: resolvedSeatId,
          cameraId: resolvedCameraId,
          playerName: resolvedPlayerName,
          cards: result.cards,
        });
      }

      const record = {
        event_id: eventId,
        table_id: typeof table_id === "string" ? table_id : authCtx.key,
        ...(authCtx.user ? { owner_id: authCtx.user.id } : {}),
        seat_id: resolvedSeatId,
        camera_id: resolvedCameraId,
        timestamp: typeof timestamp === "string" ? timestamp : new Date().toISOString(),
        status: result.cards.length > 0 ? "success" : "no_cards",
        card: cardString,
        cards: result.cards,
        confidence: topConfidence,
        notes: result.notes,
        durationMs: result.durationMs,
      };
      recentRecognitionEvents.unshift(record);
      if (recentRecognitionEvents.length > 100) {
        recentRecognitionEvents.length = 100;
      }

      res.json(record);
    } catch (err) {
      if (res.writableEnded || controller.signal.aborted) {
        return;
      }
      sendVlmError(res, err, "Recognition event processing failed");
    } finally {
      res.off("close", onClose);
    }
  });

  app.get("/api/overlay/token", mutationLimiter, (req, res) => {
    const authCtx = authorizeTableMutation(req, res, req.query.table);
    if (!authCtx) return;
    res.json({
      tableId: authCtx.key,
      obsToken: auth.isEnabled() ? auth.signObsToken(authCtx.key) : "",
    });
  });

  app.get("/api/overlay/state", readLimiter, (req, res) => {
    const access = authorizeOverlayRead(req, res, false);
    if (!access) return;
    res.json(getOverlayHub(access.key).getSnapshot());
  });

  app.get("/api/overlay/stream", streamLimiter, (req, res) => {
    const access = authorizeOverlayRead(req, res, false);
    if (!access) return;
    const role = req.query.role === "control" ? "control" : "obs";
    const detach = getOverlayHub(access.key).addSseClient(res, role);
    req.on("close", detach);
  });

  app.post("/api/overlay/publish", mutationLimiter, (req, res) => {
    const { cards, immediate, seatId, cameraId, playerName, tableId } = req.body ?? {};
    const authCtx = authorizeTableMutation(req, res, tableId ?? req.query.table);
    if (!authCtx) return;
    if (!Array.isArray(cards)) {
      res.status(400).json({ error: "Expected { cards: [...] } in request body" });
      return;
    }
    const hub = getOverlayHub(authCtx.key);
    const sanitized = sanitizeOverlayCards(cards);
    const hasSeat = typeof seatId === "string" && seatId.trim().length > 0;
    const snapshot =
      sanitized.length > 0
        ? hasSeat
          ? hub.publishSeatCards({
              seatId: seatId.trim(),
              cameraId: typeof cameraId === "string" ? cameraId.trim() : undefined,
              playerName: typeof playerName === "string" ? playerName.trim() : undefined,
              cards: sanitized,
              immediate: Boolean(immediate),
            })
          : hub.publishCards(sanitized, Boolean(immediate))
        : hub.resetHand(Boolean(immediate), hasSeat ? seatId.trim() : undefined);
    res.json(snapshot);
  });

  app.post("/api/overlay/seats", mutationLimiter, (req, res) => {
    const authCtx = authorizeTableMutation(req, res, req.body?.tableId ?? req.query.table);
    if (!authCtx) return;
    const rawSeats = req.body?.seats;
    if (!Array.isArray(rawSeats)) {
      res.status(400).json({ error: "Expected { seats: [...] } in request body" });
      return;
    }
    const hub = getOverlayHub(authCtx.key);
    const normalized = rawSeats
      .filter((s: unknown): s is Record<string, unknown> => Boolean(s && typeof s === "object"))
      .map((s) => ({
        seatId: String(s.seatId ?? s.seat_id ?? "").trim(),
        cameraId:
          typeof (s.cameraId ?? s.camera_id) === "string"
            ? String(s.cameraId ?? s.camera_id).trim()
            : undefined,
        playerName:
          typeof (s.playerName ?? s.player_name) === "string"
            ? String(s.playerName ?? s.player_name).trim()
            : undefined,
        connected: Boolean(s.connected ?? s.camera_connected),
      }))
      .filter((s) => s.seatId.length > 0);
    res.json(hub.syncConnectedSeats(normalized));
  });

  app.post("/api/overlay/reset", mutationLimiter, (req, res) => {
    const { immediate, seatId, tableId } = req.body ?? {};
    const authCtx = authorizeTableMutation(req, res, tableId ?? req.query.table);
    if (!authCtx) return;
    const hub = getOverlayHub(authCtx.key);
    res.json(
      hub.resetHand(
        Boolean(immediate),
        typeof seatId === "string" && seatId.trim() ? seatId.trim() : undefined
      )
    );
  });

  app.post("/api/overlay/config", mutationLimiter, (req, res) => {
    const authCtx = authorizeTableMutation(req, res, req.body?.tableId ?? req.query.table);
    if (!authCtx) return;
    if (!req.body || typeof req.body !== "object") {
      res.status(400).json({ error: "Expected JSON config object" });
      return;
    }
    const hub = getOverlayHub(authCtx.key);
    res.json(hub.updateConfig(req.body));
  });

  app.get("/api/templates", readLimiter, (req, res) => {
    if (requireApiUser(req, res) === false) return;
    res.json(store.loadPayload());
  });

  app.post("/api/templates/calibrate", mutationLimiter, (req, res) => {
    if (requireApiUser(req, res) === false) return;
    try {
      const { cardCode, rankMask, suitMask } = req.body ?? {};
      if (
        typeof cardCode !== "string" ||
        !rankMask?.width ||
        !rankMask?.height ||
        !Array.isArray(rankMask?.pixels) ||
        !suitMask?.width ||
        !suitMask?.height ||
        !Array.isArray(suitMask?.pixels)
      ) {
        res.status(400).json({ error: "Expected { cardCode, rankMask, suitMask }" });
        return;
      }

      const saved = store.saveCalibrationPair({ cardCode, rankMask, suitMask });
      const payload = store.loadPayload();
      library.loadFromPayload(payload);
      res.json({ ok: true, saved, templates: payload });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Calibration failed";
      res.status(400).json({ error: message });
    }
  });

  app.delete("/api/templates/deck", mutationLimiter, (req, res) => {
    if (requireApiUser(req, res) === false) return;
    store.clearDeckTemplates();
    const payload = store.loadPayload();
    library.loadFromPayload(payload);
    res.json({ ok: true, templates: payload });
  });

  app.post("/api/detect-frame", aiLimiter, (req, res) => {
    if (requireApiUser(req, res) === false) return;
    try {
      const { imageBase64 } = req.body ?? {};
      if (typeof imageBase64 !== "string" || imageBase64.length === 0) {
        res.status(400).json({ error: "Expected { imageBase64 } in request body" });
        return;
      }
      const cleanB64 = imageBase64.replace(/^data:image\/\w+;base64,/, "");
      const buf = Buffer.from(cleanB64, "base64");
      const frame = decodeImageBuffer(buf);
      const result = analyzeFrame(frame, cfg, recognizer);

      res.json({
        width: frame.width,
        height: frame.height,
        durationMs: Number(result.durationMs.toFixed(2)),
        detections: result.predictions.map((p) => ({
          rank: p.rank,
          suit: p.suit,
          confidence: Number(p.confidence.toFixed(3)),
          rankScore: Number(p.rankScore.toFixed(3)),
          suitScore: Number(p.suitScore.toFixed(3)),
          accepted: p.accepted,
          rejectReason: p.rejectReason,
          isRed: p.candidate.isRed,
          cornerBox: p.candidate.cornerBox,
          rankBox: p.candidate.rankBox,
          suitBox: p.candidate.suitBox,
        })),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Detection failed";
      res.status(400).json({ error: message });
    }
  });

  if (fs.existsSync(staticDir)) {
    const overlayHtml = path.join(staticDir, "overlay.html");
    app.get("/overlay", (req, res) => {
      if (!authorizeOverlayRead(req, res, true)) return;
      if (fs.existsSync(overlayHtml)) {
        res.sendFile(overlayHtml);
      } else {
        res.status(404).send("Overlay page not built yet");
      }
    });
    app.use((req, res, next) => {
      if (
        (req.path === "/" || req.path === "/index.html") &&
        auth.isEnabled() &&
        !auth.getSessionUser(req)
      ) {
        const rt = req.originalUrl && req.originalUrl !== "/" ? `?returnTo=${encodeURIComponent(req.originalUrl)}` : "";
        res.redirect(`/login${rt}`);
        return;
      }
      next();
    });
    app.use(express.static(staticDir));
    app.get("/{*splat}", (req, res) => {
      if (auth.isEnabled() && !auth.getSessionUser(req)) {
        const rt = req.originalUrl ? `?returnTo=${encodeURIComponent(req.originalUrl)}` : "";
        res.redirect(`/login${rt}`);
        return;
      }
      res.sendFile(path.join(staticDir, "index.html"));
    });
  }

  return app;
}
