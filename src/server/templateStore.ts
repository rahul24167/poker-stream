import fs from "node:fs";
import path from "node:path";
import { RANKS, SUITS } from "../cv/config.js";
import type { Rank, SerializedTemplate, Suit, TemplatePayload } from "../cv/types.js";
import { decodeGrayscalePngMask, encodeMaskToPng } from "./imageIo.js";

const SUIT_SHORT_TO_FULL: Record<string, Suit> = {
  s: "spades",
  h: "hearts",
  d: "diamonds",
  c: "clubs",
};

export function parseCardCode(code: string): { rank: Rank; suit: Suit } {
  const clean = code.trim();
  if (clean.length < 2) {
    throw new Error(`Invalid card code "${code}". Expected e.g. "Qh" or "10s".`);
  }
  const suitChar = clean.slice(-1).toLowerCase();
  const rankPart = clean.slice(0, -1).toUpperCase() as Rank;
  const suit = SUIT_SHORT_TO_FULL[suitChar];
  if (!suit) {
    throw new Error(`Unknown suit "${suitChar}" in "${code}". Use s, h, d, or c.`);
  }
  if (!RANKS.includes(rankPart)) {
    throw new Error(`Unknown rank "${rankPart}" in "${code}".`);
  }
  return { rank: rankPart, suit };
}

function readFolderTemplates(
  folder: string,
  validLabels: readonly string[],
  source: "deck" | "default"
): SerializedTemplate[] {
  if (!fs.existsSync(folder)) return [];
  const entries = fs.readdirSync(folder).filter((f) => f.endsWith(".png")).sort();
  const out: SerializedTemplate[] = [];

  for (const filename of entries) {
    const stem = path.basename(filename, ".png");
    const label = stem.split("_")[0];
    if (!validLabels.includes(label)) continue;

    const buf = fs.readFileSync(path.join(folder, filename));
    const { width, height, pixels } = decodeGrayscalePngMask(buf);
    out.push({ label, width, height, pixels, source });
  }
  return out;
}

function nextVariantPath(folder: string, label: string): string {
  fs.mkdirSync(folder, { recursive: true });
  const first = path.join(folder, `${label}.png`);
  if (!fs.existsSync(first)) return first;
  let idx = 1;
  while (true) {
    const candidate = path.join(folder, `${label}_${idx}.png`);
    if (!fs.existsSync(candidate)) return candidate;
    idx++;
  }
}

export class DiskTemplateStore {
  public readonly defaultDir: string;
  public readonly deckDir: string;

  constructor(templatesRoot: string) {
    this.defaultDir = path.join(templatesRoot, "default");
    this.deckDir = path.join(templatesRoot, "deck");
  }

  public loadPayload(): TemplatePayload {
    const defRanks = readFolderTemplates(path.join(this.defaultDir, "ranks"), RANKS, "default");
    const deckRanks = readFolderTemplates(path.join(this.deckDir, "ranks"), RANKS, "deck");
    const defSuits = readFolderTemplates(path.join(this.defaultDir, "suits"), SUITS, "default");
    const deckSuits = readFolderTemplates(path.join(this.deckDir, "suits"), SUITS, "deck");

    const calRankSet = new Set(deckRanks.map((t) => t.label));
    const calSuitSet = new Set(deckSuits.map((t) => t.label));

    return {
      ranks: [...defRanks, ...deckRanks],
      suits: [...defSuits, ...deckSuits],
      calibratedSummary: {
        ranks: calRankSet.size,
        suits: calSuitSet.size,
      },
    };
  }

  public saveCalibrationPair(params: {
    cardCode: string;
    rankMask: { width: number; height: number; pixels: number[] };
    suitMask: { width: number; height: number; pixels: number[] };
  }): { rankFile: string; suitFile: string } {
    const { rank, suit } = parseCardCode(params.cardCode);

    const rankPath = nextVariantPath(path.join(this.deckDir, "ranks"), rank);
    const suitPath = nextVariantPath(path.join(this.deckDir, "suits"), suit);

    fs.writeFileSync(
      rankPath,
      encodeMaskToPng(params.rankMask.width, params.rankMask.height, params.rankMask.pixels)
    );
    fs.writeFileSync(
      suitPath,
      encodeMaskToPng(params.suitMask.width, params.suitMask.height, params.suitMask.pixels)
    );

    return {
      rankFile: path.basename(rankPath),
      suitFile: path.basename(suitPath),
    };
  }

  public clearDeckTemplates(): void {
    if (fs.existsSync(this.deckDir)) {
      fs.rmSync(this.deckDir, { recursive: true, force: true });
    }
  }
}
