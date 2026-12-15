import fs from "node:fs";
import path from "node:path";
import express, { type Express } from "express";
import { createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import { decodeImageBuffer } from "./imageIo.js";
import { OverlayHub, sanitizeOverlayCards } from "./overlayHub.js";
import { DiskTemplateStore } from "./templateStore.js";
import { getVlmConfigSummary, identifyCardsWithVlm, type VlmClientOptions } from "./vlmClient.js";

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
  const overlayHub = options.overlayHub ?? new OverlayHub();

  const app = express();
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
      const { imageBase64, provider, model, baseUrl, apiKey, maxCards, hint, publishToOverlay } =
        req.body ?? {};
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
        if (result.cards.length > 0) {
          overlayHub.publishCards(result.cards);
        } else {
          overlayHub.resetHand();
        }
      }

      res.json(result);
    } catch (err) {
      if (res.writableEnded || controller.signal.aborted) {
        return;
      }
      const message = err instanceof Error ? err.message : "VLM identification failed";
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
    } finally {
      res.off("close", onClose);
    }
  });

  app.get("/api/overlay/state", (_req, res) => {
    res.json(overlayHub.getSnapshot());
  });

  app.get("/api/overlay/stream", (req, res) => {
    const role = req.query.role === "control" ? "control" : "obs";
    const detach = overlayHub.addSseClient(res, role);
    req.on("close", detach);
  });

  app.post("/api/overlay/publish", (req, res) => {
    const { cards, immediate } = req.body ?? {};
    if (!Array.isArray(cards)) {
      res.status(400).json({ error: "Expected { cards: [...] } in request body" });
      return;
    }
    const sanitized = sanitizeOverlayCards(cards);
    const snapshot =
      sanitized.length > 0
        ? overlayHub.publishCards(sanitized, Boolean(immediate))
        : overlayHub.resetHand(Boolean(immediate));
    res.json(snapshot);
  });

  app.post("/api/overlay/reset", (req, res) => {
    const { immediate } = req.body ?? {};
    res.json(overlayHub.resetHand(Boolean(immediate)));
  });

  app.post("/api/overlay/config", (req, res) => {
    if (!req.body || typeof req.body !== "object") {
      res.status(400).json({ error: "Expected JSON config object" });
      return;
    }
    res.json(overlayHub.updateConfig(req.body));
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
