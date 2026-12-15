import fs from "node:fs";
import path from "node:path";
import { SUIT_UNICODE, createDefaultConfig } from "../cv/config.js";
import { analyzeFrame } from "../cv/pipeline.js";
import { CardRecognizer } from "../cv/recognizer.js";
import { TemplateLibrary } from "../cv/templates.js";
import { decodeImageBuffer } from "../server/imageIo.js";
import { DiskTemplateStore } from "../server/templateStore.js";
import { identifyCardsWithVlm } from "../server/vlmClient.js";
import type { VlmProvider } from "../vlm/types.js";

function readFlagValue(args: string[], flag: string): string | undefined {
  const prefix = `${flag}=`;
  const eqArg = args.find((a) => a.startsWith(prefix));
  if (eqArg) return eqArg.slice(prefix.length);
  const idx = args.indexOf(flag);
  if (idx >= 0 && idx + 1 < args.length) return args[idx + 1];
  return undefined;
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const flagValues = new Set<string>();
  for (const flag of ["--provider", "--model", "--base-url", "--api-key"]) {
    const val = readFlagValue(args, flag);
    if (val && !args.some((a) => a === `${flag}=${val}`)) {
      flagValues.add(val);
    }
  }

  const imageArg = args.find((a) => !a.startsWith("-") && !flagValues.has(a));
  const showAll = args.includes("--debug");
  const asJson = args.includes("--json");
  const useVlm = args.includes("--vlm") || args.includes("--ai");

  if (!imageArg) {
    console.error(
      "Usage: npm run test:image -- <path-to-image> [--vlm] [--provider=gemini|ollama|openai] [--model=...] [--base-url=...] [--debug] [--json]"
    );
    process.exit(1);
  }

  const imagePath = path.resolve(imageArg);
  const buf = fs.readFileSync(imagePath);

  if (useVlm) {
    const provider = readFlagValue(args, "--provider") as VlmProvider | undefined;
    const model = readFlagValue(args, "--model");
    const baseUrl = readFlagValue(args, "--base-url");
    const apiKey = readFlagValue(args, "--api-key");

    const result = await identifyCardsWithVlm({
      imageBase64: buf.toString("base64"),
      provider,
      model,
      baseUrl,
      apiKey,
    });

    if (asJson) {
      console.log(JSON.stringify({ image: imagePath, ...result }, null, 2));
      return;
    }

    console.log(
      `VLM (${result.provider}/${result.model}) identified image in ${result.durationMs.toFixed(0)}ms`
    );
    if (result.cards.length === 0) {
      console.log(`  No readable cards found. ${result.notes ? `(${result.notes})` : ""}`);
    } else {
      for (const c of result.cards) {
        const sym = SUIT_UNICODE[c.suit];
        console.log(
          `  CARD: ${c.rank}${sym} (${c.rank} of ${c.suit}) conf=${c.confidence.toFixed(2)}`
        );
      }
      if (result.notes) console.log(`  Notes: ${result.notes}`);
    }
    return;
  }

  const frame = decodeImageBuffer(buf);

  const cfg = createDefaultConfig();
  const store = new DiskTemplateStore(path.join(process.cwd(), "templates"));
  const library = new TemplateLibrary(cfg.recognizer, store.loadPayload());
  const recognizer = new CardRecognizer(cfg.recognizer, library, cfg.detector);

  const result = analyzeFrame(frame, cfg, recognizer);
  const accepted = result.predictions.filter((p) => p.accepted);

  if (asJson) {
    console.log(
      JSON.stringify(
        {
          image: imagePath,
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
            cornerBox: p.candidate.cornerBox,
          })),
        },
        null,
        2
      )
    );
    return;
  }

  console.log(
    `Frame ${frame.width}x${frame.height} processed in ${result.durationMs.toFixed(1)}ms ` +
      `(deck templates: ${library.calibratedRanks}/13 ranks, ${library.calibratedSuits}/4 suits)`
  );

  if (accepted.length === 0) {
    console.log("  No confident cards detected.");
  } else {
    for (const p of accepted) {
      const sym = p.suit !== "?" ? SUIT_UNICODE[p.suit] : "?";
      console.log(
        `  DETECTED: ${p.rank}${sym} (${p.rank} of ${p.suit}) ` +
          `conf=${p.confidence.toFixed(2)} (R:${p.rankScore.toFixed(2)} S:${p.suitScore.toFixed(2)}) ` +
          `box=(${p.candidate.cornerBox.x},${p.candidate.cornerBox.y},${p.candidate.cornerBox.w},${p.candidate.cornerBox.h})`
      );
    }
  }

  if (showAll) {
    for (const p of result.predictions.filter((x) => !x.accepted)) {
      console.log(
        `  [rejected] ${p.rank} of ${p.suit} (${p.rejectReason}) ` +
          `box=(${p.candidate.cornerBox.x},${p.candidate.cornerBox.y},${p.candidate.cornerBox.w},${p.candidate.cornerBox.h})`
      );
    }
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
