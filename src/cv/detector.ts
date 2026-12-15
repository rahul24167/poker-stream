import type { DetectorConfig, PreprocessConfig } from "./config.js";
import type { BinaryMask, Box, CardCornerCandidate, PreprocessedFrame } from "./types.js";

interface ComponentStat {
  id: number;
  x: number;
  y: number;
  w: number;
  h: number;
  area: number;
}

interface ComponentResult {
  labels: Int32Array;
  stats: ComponentStat[];
}

/** Fast iterative 8-connected component labeling using a typed BFS queue. */
function connectedComponents(mask: Uint8Array, width: number, height: number): ComponentResult {
  const total = width * height;
  const labels = new Int32Array(total);
  const queue = new Int32Array(total);
  const stats: ComponentStat[] = [];
  let nextId = 1;

  for (let startIdx = 0; startIdx < total; startIdx++) {
    if (mask[startIdx] === 0 || labels[startIdx] !== 0) continue;

    const id = nextId++;
    labels[startIdx] = id;
    let qHead = 0;
    let qTail = 0;
    queue[qTail++] = startIdx;

    let minX = startIdx % width;
    let maxX = minX;
    let minY = Math.floor(startIdx / width);
    let maxY = minY;
    let area = 0;

    while (qHead < qTail) {
      const idx = queue[qHead++];
      area++;
      const x = idx % width;
      const y = (idx - x) / width;

      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y + 1 < height ? y + 1 : height - 1;
      const x0 = x > 0 ? x - 1 : 0;
      const x1 = x + 1 < width ? x + 1 : width - 1;

      for (let ny = y0; ny <= y1; ny++) {
        const rowOff = ny * width;
        for (let nx = x0; nx <= x1; nx++) {
          const nIdx = rowOff + nx;
          if (mask[nIdx] !== 0 && labels[nIdx] === 0) {
            labels[nIdx] = id;
            queue[qTail++] = nIdx;
          }
        }
      }
    }

    stats.push({
      id,
      x: minX,
      y: minY,
      w: maxX - minX + 1,
      h: maxY - minY + 1,
      area,
    });
  }

  return { labels, stats };
}

function extractMaskCrop(
  labels: Int32Array,
  imgWidth: number,
  box: Box,
  compId: number
): BinaryMask {
  const data = new Uint8Array(box.w * box.h);
  for (let dy = 0; dy < box.h; dy++) {
    const srcRow = (box.y + dy) * imgWidth + box.x;
    const dstRow = dy * box.w;
    for (let dx = 0; dx < box.w; dx++) {
      if (labels[srcRow + dx] === compId) {
        data[dstRow + dx] = 255;
      }
    }
  }
  return { width: box.w, height: box.h, data };
}

export function tightCropMask(mask: BinaryMask): BinaryMask {
  let minX = mask.width;
  let minY = mask.height;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < mask.height; y++) {
    const rowOff = y * mask.width;
    for (let x = 0; x < mask.width; x++) {
      if (mask.data[rowOff + x] > 127) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) return mask;
  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const srcOff = (minY + y) * mask.width + minX;
    const dstOff = y * w;
    for (let x = 0; x < w; x++) {
      out[dstOff + x] = mask.data[srcOff + x];
    }
  }
  return { width: w, height: h, data: out };
}

function rotateMaskUpright(mask: BinaryMask, angleDeg: number): BinaryMask {
  if (Math.abs(angleDeg) < 2.5) return tightCropMask(mask);

  const diag = Math.ceil(Math.hypot(mask.width, mask.height)) + 4;
  const cx = mask.width / 2;
  const cy = mask.height / 2;
  const dcx = diag / 2;
  const dcy = diag / 2;

  const rad = (angleDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  const out = new Uint8Array(diag * diag);
  for (let dy = 0; dy < diag; dy++) {
    const oy = dy - dcy;
    for (let dx = 0; dx < diag; dx++) {
      const ox = dx - dcx;
      // Inverse map from rotated canvas back into source mask
      const sx = Math.round(cos * ox + sin * oy + cx);
      const sy = Math.round(-sin * ox + cos * oy + cy);
      if (sx >= 0 && sx < mask.width && sy >= 0 && sy < mask.height) {
        out[dy * diag + dx] = mask.data[sy * mask.width + sx];
      }
    }
  }

  return tightCropMask({ width: diag, height: diag, data: out });
}

function splitTallComponent(
  mask: BinaryMask,
  box: Box,
  minRankH: number
): Array<{ box: Box; mask: BinaryMask }> {
  if (box.h <= 1.75 * box.w || box.h < 2 * minRankH || box.w < 16) {
    return [{ box, mask }];
  }

  const rowSums = new Int32Array(box.h);
  let maxRowWidth = 0;
  for (let y = 0; y < box.h; y++) {
    let sum = 0;
    const rowOff = y * box.w;
    for (let x = 0; x < box.w; x++) {
      if (mask.data[rowOff + x] > 0) sum++;
    }
    rowSums[y] = sum;
    if (sum > maxRowWidth) maxRowWidth = sum;
  }

  const yLo = Math.floor(0.38 * box.h);
  const yHi = Math.floor(0.68 * box.h);
  if (yHi <= yLo || maxRowWidth === 0) return [{ box, mask }];

  let splitRel = yLo;
  let minRowSum = rowSums[yLo];
  for (let y = yLo + 1; y < yHi; y++) {
    if (rowSums[y] < minRowSum) {
      minRowSum = rowSums[y];
      splitRel = y;
    }
  }

  if (minRowSum > 0.22 * maxRowWidth) return [{ box, mask }];

  const topData = mask.data.slice(0, splitRel * box.w);
  const topCropped = tightCropMask({ width: box.w, height: splitRel, data: topData });

  // Find bounding offset inside top slice for accurate box coordinates
  let minX = box.w;
  let minY = splitRel;
  for (let y = 0; y < splitRel; y++) {
    for (let x = 0; x < box.w; x++) {
      if (topData[y * box.w + x] > 0) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
      }
    }
  }
  if (minX === box.w) return [{ box, mask }];

  return [
    {
      box: { x: box.x + minX, y: box.y + minY, w: topCropped.width, h: topCropped.height },
      mask: topCropped,
    },
  ];
}

function histPercentile(hist: Uint32Array, total: number, q: number): number {
  if (total === 0) return 0;
  const target = Math.floor((q / 100) * (total - 1));
  let cum = 0;
  for (let v = 0; v < 256; v++) {
    cum += hist[v];
    if (cum > target) return v;
  }
  return 255;
}

const _grayHist = new Uint32Array(256);
const _satHist = new Uint32Array(256);

function computeLocalPaperRgb(
  prep: PreprocessedFrame,
  box: Box,
  pad: number
): { paperR: number; paperG: number; paperB: number; p85: number; paperSat: number } | null {
  const px0 = Math.max(0, box.x - pad);
  const py0 = Math.max(0, box.y - pad);
  const px1 = Math.min(prep.width, box.x + box.w + pad);
  const py1 = Math.min(prep.height, box.y + box.h + pad);

  _grayHist.fill(0);
  let total = 0;
  for (let y = py0; y < py1; y++) {
    const rowOff = y * prep.width;
    for (let x = px0; x < px1; x++) {
      _grayHist[prep.gray[rowOff + x]]++;
      total++;
    }
  }
  if (total === 0) return null;

  const p85 = histPercentile(_grayHist, total, 85);
  const p70 = histPercentile(_grayHist, total, 70);

  _satHist.fill(0);
  let brightCount = 0;
  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  for (let y = py0; y < py1; y++) {
    const rowOff = y * prep.width;
    for (let x = px0; x < px1; x++) {
      const idx = rowOff + x;
      if (prep.gray[idx] >= p70) {
        _satHist[prep.sat[idx]]++;
        const p = idx * 4;
        rSum += prep.rgba[p];
        gSum += prep.rgba[p + 1];
        bSum += prep.rgba[p + 2];
        brightCount++;
      }
    }
  }
  if (brightCount === 0) return null;
  const paperSat = histPercentile(_satHist, brightCount, 50);

  return {
    paperR: rSum / brightCount,
    paperG: gSum / brightCount,
    paperB: bSum / brightCount,
    p85,
    paperSat,
  };
}

/**
 * Paper-normalized redness index in [-1, +1].
 * Dividing ink RGB by local cardstock RGB makes red vs black invariant to
 * dim shadows and cool/warm camera white balance.
 */
function measureChromaRed(
  prep: PreprocessedFrame,
  box: Box,
  inkMask: BinaryMask,
  paperR: number,
  paperG: number,
  paperB: number
): { chromaRed: number; meanInkGray: number; fgCount: number } {
  let inkGraySum = 0;
  let inkRSum = 0;
  let inkGSum = 0;
  let inkBSum = 0;
  let fgCount = 0;

  for (let dy = 0; dy < box.h; dy++) {
    const imgRow = (box.y + dy) * prep.width + box.x;
    const maskRow = dy * box.w;
    for (let dx = 0; dx < box.w; dx++) {
      if (inkMask.data[maskRow + dx] > 0) {
        const idx = imgRow + dx;
        inkGraySum += prep.gray[idx];
        const p = idx * 4;
        inkRSum += prep.rgba[p];
        inkGSum += prep.rgba[p + 1];
        inkBSum += prep.rgba[p + 2];
        fgCount++;
      }
    }
  }

  if (fgCount === 0) return { chromaRed: 0, meanInkGray: 0, fgCount: 0 };

  const rRef = inkRSum / fgCount / Math.max(paperR, 12);
  const gRef = inkGSum / fgCount / Math.max(paperG, 12);
  const bRef = inkBSum / fgCount / Math.max(paperB, 12);
  const gbRef = 0.5 * (gRef + bRef);
  const chromaRed = (rRef - gbRef) / Math.max(rRef + gbRef, 0.05);

  return {
    chromaRed,
    meanInkGray: inkGraySum / fgCount,
    fgCount,
  };
}

function localPaperOk(
  prep: PreprocessedFrame,
  box: Box,
  inkMask: BinaryMask,
  cfg: DetectorConfig
): { ok: boolean; chromaRed: number; paperR: number; paperG: number; paperB: number } {
  const paper = computeLocalPaperRgb(prep, box, cfg.paperPadPx);
  if (!paper) return { ok: false, chromaRed: 0, paperR: 128, paperG: 128, paperB: 128 };
  if (paper.p85 < cfg.minPaperP85 || paper.paperSat > cfg.maxPaperSat) {
    return { ok: false, chromaRed: 0, paperR: paper.paperR, paperG: paper.paperG, paperB: paper.paperB };
  }

  const { chromaRed, meanInkGray, fgCount } = measureChromaRed(
    prep,
    box,
    inkMask,
    paper.paperR,
    paper.paperG,
    paper.paperB
  );
  const contrast = paper.p85 - meanInkGray;
  const relContrast = contrast / Math.max(paper.p85, 1);
  if (fgCount === 0 || contrast < cfg.minInkContrast || relContrast < cfg.minRelInkContrast) {
    return { ok: false, chromaRed: 0, paperR: paper.paperR, paperG: paper.paperG, paperB: paper.paperB };
  }

  return { ok: true, chromaRed, paperR: paper.paperR, paperG: paper.paperG, paperB: paper.paperB };
}

interface RawRank {
  box: Box;
  mask: BinaryMask;
  chromaRed: number;
  paperR: number;
  paperG: number;
  paperB: number;
}

function mergeTenDigits(
  rawRanks: RawRank[],
  cfg: DetectorConfig,
  redThresh: number
): RawRank[] {
  const ordered = [...rawRanks].sort((a, b) => a.box.x - b.box.x);
  const merged: RawRank[] = [];
  const used = new Set<number>();

  for (let i = 0; i < ordered.length; i++) {
    if (used.has(i)) continue;
    const b1 = ordered[i];
    let didMerge = false;

    if (b1.box.w / Math.max(b1.box.h, 1) < cfg.oneMaxAspect) {
      for (let j = 0; j < ordered.length; j++) {
        if (i === j || used.has(j)) continue;
        const b2 = ordered[j];
        const gap = b2.box.x - (b1.box.x + b1.box.w);
        const sameColor = (b1.chromaRed > redThresh) === (b2.chromaRed > redThresh);
        const hRatio = b2.box.h / Math.max(b1.box.h, 1);

        if (
          gap >= 0 &&
          gap <= cfg.tenMaxGapRatio * b1.box.h &&
          Math.abs(b1.box.y - b2.box.y) <= cfg.tenMaxYDiffRatio * b1.box.h &&
          hRatio >= 0.7 &&
          hRatio <= 1.35 &&
          sameColor
        ) {
          const nx = Math.min(b1.box.x, b2.box.x);
          const ny = Math.min(b1.box.y, b2.box.y);
          const nw = Math.max(b1.box.x + b1.box.w, b2.box.x + b2.box.w) - nx;
          const nh = Math.max(b1.box.y + b1.box.h, b2.box.y + b2.box.h) - ny;
          const combined = new Uint8Array(nw * nh);

          for (const part of [b1, b2]) {
            const ox = part.box.x - nx;
            const oy = part.box.y - ny;
            for (let y = 0; y < part.box.h; y++) {
              for (let x = 0; x < part.box.w; x++) {
                const v = part.mask.data[y * part.box.w + x];
                if (v > combined[(oy + y) * nw + (ox + x)]) {
                  combined[(oy + y) * nw + (ox + x)] = v;
                }
              }
            }
          }

          merged.push({
            box: { x: nx, y: ny, w: nw, h: nh },
            mask: { width: nw, height: nh, data: combined },
            chromaRed: 0.5 * (b1.chromaRed + b2.chromaRed),
            paperR: 0.5 * (b1.paperR + b2.paperR),
            paperG: 0.5 * (b1.paperG + b2.paperG),
            paperB: 0.5 * (b1.paperB + b2.paperB),
          });
          used.add(i);
          used.add(j);
          didMerge = true;
          break;
        }
      }
    }

    if (!didMerge) {
      merged.push(b1);
      used.add(i);
    }
  }

  return merged;
}

/** Binary 3x3 morphological opening (erode then dilate) to break 1-2px border seams. */
function morphOpen3x3(src: Uint8Array, w: number, h: number): Uint8Array {
  const eroded = new Uint8Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      let allFg = true;
      for (let dy = -1; dy <= 1 && allFg; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (src[(y + dy) * w + (x + dx)] === 0) {
            allFg = false;
            break;
          }
        }
      }
      if (allFg) eroded[y * w + x] = 255;
    }
  }

  const opened = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (eroded[y * w + x] === 0) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = x + dx;
          if (nx >= 0 && nx < w) opened[ny * w + nx] = 255;
        }
      }
    }
  }
  return opened;
}

function extractSuitBelow(
  prep: PreprocessedFrame,
  rank: RawRank,
  ppCfg: PreprocessConfig,
  detCfg: DetectorConfig
): { box: Box; mask: BinaryMask; chromaRed: number } | null {
  const rankBox = rank.box;
  const sx0 = Math.max(0, Math.floor(rankBox.x - detCfg.suitXPadRatio * rankBox.w));
  const sx1 = Math.min(prep.width, Math.floor(rankBox.x + (1 + detCfg.suitXPadRatio) * rankBox.w));
  const sy0 = Math.min(prep.height, Math.floor(rankBox.y + detCfg.suitYStartRatio * rankBox.h));
  const sy1 = Math.min(prep.height, Math.floor(rankBox.y + detCfg.suitYEndRatio * rankBox.h));

  const sw = sx1 - sx0;
  const sh = sy1 - sy0;
  if (sw < 12 || sh < 12) return null;

  const rawMask = new Uint8Array(sw * sh);
  for (let y = 0; y < sh; y++) {
    const imgRow = (sy0 + y) * prep.width + sx0;
    const dstRow = y * sw;
    for (let x = 0; x < sw; x++) {
      const idx = imgRow + x;
      if (prep.darkRatio[idx] > ppCfg.darkRatioThresh && prep.paperBg[idx] > ppCfg.minPaperBg) {
        rawMask[dstRow + x] = 255;
      }
    }
  }

  const smask = morphOpen3x3(rawMask, sw, sh);
  const { labels, stats } = connectedComponents(smask, sw, sh);
  const rankCx = rankBox.x + rankBox.w * 0.5 - sx0;
  const rankIsRed = rank.chromaRed > detCfg.redChromaThresh;

  let best: { area: number; box: Box; mask: BinaryMask; chromaRed: number } | null = null;

  for (const st of stats) {
    if (
      st.area < detCfg.minSuitArea ||
      st.h < detCfg.minSuitHRatio * rankBox.h ||
      st.w < detCfg.minSuitWRatio * rankBox.h
    ) {
      continue;
    }

    const kcx = st.x + st.w * 0.5;
    if (Math.abs(kcx - rankCx) > detCfg.maxSuitCenterOffsetRatio * Math.max(rankBox.w, rankBox.h)) {
      continue;
    }

    const absBox: Box = { x: sx0 + st.x, y: sy0 + st.y, w: st.w, h: st.h };
    const compMask = extractMaskCrop(labels, sw, { x: st.x, y: st.y, w: st.w, h: st.h }, st.id);

    // Use local cardstock color right around the suit if available, falling back to rank paper RGB
    const suitPaper = computeLocalPaperRgb(prep, absBox, 6);
    const pR = suitPaper && suitPaper.p85 > 45 ? suitPaper.paperR : rank.paperR;
    const pG = suitPaper && suitPaper.p85 > 45 ? suitPaper.paperG : rank.paperG;
    const pB = suitPaper && suitPaper.p85 > 45 ? suitPaper.paperB : rank.paperB;

    const { chromaRed: suitChroma, fgCount } = measureChromaRed(prep, absBox, compMask, pR, pG, pB);
    if (fgCount === 0) continue;

    const suitIsRed = suitChroma > detCfg.redChromaThresh;
    // Reject only when Rank and Suit clearly contradict in color (allow borderline shadow cases)
    if (suitIsRed !== rankIsRed && Math.abs(rank.chromaRed - suitChroma) > 0.18) {
      continue;
    }

    if (best === null || st.area > best.area) {
      best = {
        area: st.area,
        box: absBox,
        mask: compMask,
        chromaRed: suitChroma,
      };
    }
  }

  return best ? { box: best.box, mask: best.mask, chromaRed: best.chromaRed } : null;
}

/**
 * Stage 2: Detect all candidate (Rank, Suit) card corners in a preprocessed frame.
 */
export function detectCardCorners(
  prep: PreprocessedFrame,
  ppCfg: PreprocessConfig,
  detCfg: DetectorConfig
): CardCornerCandidate[] {
  const { labels, stats } = connectedComponents(prep.strokeMask, prep.width, prep.height);

  let roiPx: [number, number, number, number] | null = null;
  if (detCfg.roiNorm !== null) {
    const [rx0, ry0, rx1, ry1] = detCfg.roiNorm;
    roiPx = [
      Math.floor(rx0 * prep.width),
      Math.floor(ry0 * prep.height),
      Math.floor(rx1 * prep.width),
      Math.floor(ry1 * prep.height),
    ];
  }

  const maxH = Math.floor(detCfg.maxRankHRatio * prep.height);
  const maxW = Math.floor(detCfg.maxRankWRatio * prep.width);
  const rawRanks: RawRank[] = [];

  for (const st of stats) {
    if (
      st.h < detCfg.minRankH ||
      st.h > maxH * 2 ||
      st.w < detCfg.minRankW ||
      st.w > maxW ||
      st.area < detCfg.minRankArea
    ) {
      continue;
    }

    if (roiPx !== null) {
      const cx = st.x + st.w / 2;
      const cy = st.y + st.h / 2;
      if (cx < roiPx[0] || cx > roiPx[2] || cy < roiPx[1] || cy > roiPx[3]) continue;
    }

    const compMask = extractMaskCrop(labels, prep.width, st, st.id);
    for (const piece of splitTallComponent(compMask, st, detCfg.minRankH)) {
      if (piece.box.h > maxH || piece.box.h < detCfg.minRankH) continue;
      const paperRes = localPaperOk(prep, piece.box, piece.mask, detCfg);
      if (paperRes.ok) {
        rawRanks.push({
          box: piece.box,
          mask: piece.mask,
          chromaRed: paperRes.chromaRed,
          paperR: paperRes.paperR,
          paperG: paperRes.paperG,
          paperB: paperRes.paperB,
        });
      }
    }
  }

  const mergedRanks = mergeTenDigits(rawRanks, detCfg, detCfg.redChromaThresh);
  const candidates: CardCornerCandidate[] = [];

  for (const rank of mergedRanks) {
    const suitRes = extractSuitBelow(prep, rank, ppCfg, detCfg);
    if (suitRes === null) continue;

    // Combine Rank and Suit paper-balanced redness (Rank sits in brighter light).
    const combinedChroma = 0.6 * rank.chromaRed + 0.4 * suitRes.chromaRed;
    const isRed = combinedChroma > detCfg.redChromaThresh;

    const rcx = rank.box.x + rank.box.w * 0.5;
    const rcy = rank.box.y + rank.box.h * 0.5;
    const scx = suitRes.box.x + suitRes.box.w * 0.5;
    const scy = suitRes.box.y + suitRes.box.h * 0.5;

    let tiltDeg = (Math.atan2(scx - rcx, Math.max(scy - rcy, 1)) * 180) / Math.PI;
    if (Math.abs(tiltDeg) > 35) tiltDeg = 0;

    const rankUpright = rotateMaskUpright(rank.mask, tiltDeg);
    const suitUpright = rotateMaskUpright(suitRes.mask, tiltDeg);

    const cx0 = Math.min(rank.box.x, suitRes.box.x);
    const cy0 = Math.min(rank.box.y, suitRes.box.y);
    const cx1 = Math.max(rank.box.x + rank.box.w, suitRes.box.x + suitRes.box.w);
    const cy1 = Math.max(rank.box.y + rank.box.h, suitRes.box.y + suitRes.box.h);

    candidates.push({
      rankBox: rank.box,
      suitBox: suitRes.box,
      cornerBox: { x: cx0, y: cy0, w: cx1 - cx0, h: cy1 - cy0 },
      isRed,
      rankMask: rankUpright,
      suitMask: suitUpright,
      tiltDeg,
      combinedChromaRed: combinedChroma,
      rankChromaRed: rank.chromaRed,
      suitChromaRed: suitRes.chromaRed,
    });
  }

  candidates.sort((a, b) => a.cornerBox.x - b.cornerBox.x);
  return candidates;
}
