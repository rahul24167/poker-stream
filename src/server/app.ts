import fs from "node:fs";
import path from "node:path";
import express, { type Express, type Response } from "express";
import { createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import type { Suit } from "../cv/types.js";
import { decodeImageBuffer } from "./imageIo.js";
import { OverlayHub, sanitizeOverlayCards } from "./overlayHub.js";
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

export interface AppOptions {
  templatesRoot?: string;
  staticDir?: string;
  vlmOptions?: VlmClientOptions;
  overlayHub?: OverlayHub;
}

export function createApp(options: AppOptions = {}): Express {
  const projectRoot = process.cwd();
  const templatesRoot = options.templatesRoot ?? path.join(projectRoot, "templates");
  const staticDir = options.staticDir ?? path.join(projectRoot, "dist", "client");

  const cfg = createDefaultConfig();
  const store = new DiskTemplateStore(templatesRoot);
  const library = new TemplateLibrary(cfg.recognizer, store.loadPayload());
  const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);
  const primaryOverlayHub = options.overlayHub ?? new OverlayHub();
  const tableHubs = new Map<string, OverlayHub>([["default", primaryOverlayHub]]);
  const normalizeTableId = (raw: unknown): string => {
    if (typeof raw !== "string") return "default";
    const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 48);
    if (!cleaned || cleaned === "table_01") return "default";
    return cleaned;
  };
  const getOverlayHub = (rawTableId?: unknown): OverlayHub => {
    const key = normalizeTableId(rawTableId);
    let hub = tableHubs.get(key);
    if (!hub) {
      hub = new OverlayHub();
      tableHubs.set(key, hub);
    }
    return hub;
  };
  const recentRecognitionEvents: Array<Record<string, unknown>> = [];

  const app = express();
  app.set("trust proxy", 1);
  app.use(express.json({ limit: "15mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({
      ok: true,
      version: "0.1.0",
      templates: {
        calibratedRanks: library.calibratedRanks,
        calibratedSuits: library.calibratedSuits,
      },
      vlm: {
        defaultProvider: getVlmConfigSummary(options.vlmOptions?.env).defaultProvider,
      },
    });
  });

  app.get("/api/vlm/config", (_req, res) => {
    res.json(getVlmConfigSummary(options.vlmOptions?.env));
  });

  app.post("/api/vlm/identify", async (req, res) => {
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
          apiKey,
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
        const hub = getOverlayHub(tableId ?? req.query.table);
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

  app.get("/api/recognition/events", (req, res) => {
    const filterTable = typeof req.query.table === "string" ? req.query.table.trim() : "";
    if (!filterTable) {
      res.json(recentRecognitionEvents);
      return;
    }
    res.json(recentRecognitionEvents.filter((evt) => evt.table_id === filterTable));
  });

  app.post("/api/recognition/events", async (req, res) => {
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
          apiKey,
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
        const hub = getOverlayHub(table_id ?? req.query.table);
        hub.publishSeatCards({
          seatId: resolvedSeatId,
          cameraId: resolvedCameraId,
          playerName: resolvedPlayerName,
          cards: result.cards,
        });
      }

      const record = {
        event_id: eventId,
        table_id: typeof table_id === "string" ? table_id : "table_01",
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

  app.get("/api/overlay/state", (req, res) => {
    res.json(getOverlayHub(req.query.table).getSnapshot());
  });

  app.get("/api/overlay/stream", (req, res) => {
    const role = req.query.role === "control" ? "control" : "obs";
    const detach = getOverlayHub(req.query.table).addSseClient(res, role);
    req.on("close", detach);
  });

  app.post("/api/overlay/publish", (req, res) => {
    const { cards, immediate, seatId, cameraId, playerName, tableId } = req.body ?? {};
    if (!Array.isArray(cards)) {
      res.status(400).json({ error: "Expected { cards: [...] } in request body" });
      return;
    }
    const hub = getOverlayHub(tableId ?? req.query.table);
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

  app.post("/api/overlay/seats", (req, res) => {
    const rawSeats = req.body?.seats;
    if (!Array.isArray(rawSeats)) {
      res.status(400).json({ error: "Expected { seats: [...] } in request body" });
      return;
    }
    const hub = getOverlayHub(req.body?.tableId ?? req.query.table);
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

  app.post("/api/overlay/reset", (req, res) => {
    const { immediate, seatId, tableId } = req.body ?? {};
    const hub = getOverlayHub(tableId ?? req.query.table);
    res.json(
      hub.resetHand(
        Boolean(immediate),
        typeof seatId === "string" && seatId.trim() ? seatId.trim() : undefined
      )
    );
  });

  app.post("/api/overlay/config", (req, res) => {
    if (!req.body || typeof req.body !== "object") {
      res.status(400).json({ error: "Expected JSON config object" });
      return;
    }
    const hub = getOverlayHub(req.body?.tableId ?? req.query.table);
    res.json(hub.updateConfig(req.body));
  });

  app.get("/api/templates", (_req, res) => {
    res.json(store.loadPayload());
  });

  app.post("/api/templates/calibrate", (req, res) => {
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

  app.delete("/api/templates/deck", (_req, res) => {
    store.clearDeckTemplates();
    const payload = store.loadPayload();
    library.loadFromPayload(payload);
    res.json({ ok: true, templates: payload });
  });

  app.post("/api/detect-frame", (req, res) => {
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
    app.get("/overlay", (_req, res) => {
      if (fs.existsSync(overlayHtml)) {
        res.sendFile(overlayHtml);
      } else {
        res.status(404).send("Overlay page not built yet");
      }
    });
    app.use(express.static(staticDir));
    app.get("/{*splat}", (_req, res) => {
      res.sendFile(path.join(staticDir, "index.html"));
    });
  }

  return app;
}
