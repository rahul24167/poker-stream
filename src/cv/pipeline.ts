import type { V0Config } from "./config.js";
import { detectCardCorners } from "./detector.js";
import { preprocessFrame } from "./preprocess.js";
import { CardRecognizer } from "./recognizer.js";
import type { CardPrediction, PreprocessedFrame, RgbaFrame } from "./types.js";

export interface FrameAnalysisResult {
  preprocessed: PreprocessedFrame;
  predictions: CardPrediction[];
  durationMs: number;
}

/** Run Stages 1 -> 2 -> 3 on a single RGBA frame. */
export function analyzeFrame(
  frame: RgbaFrame,
  cfg: V0Config,
  recognizer: CardRecognizer
): FrameAnalysisResult {
  const t0 = performance.now();
  const preprocessed = preprocessFrame(frame, cfg.preprocess);
  const candidates = detectCardCorners(preprocessed, cfg.preprocess, cfg.detector);
  const predictions = recognizer.recognizeAll(candidates);
  return {
    preprocessed,
    predictions,
    durationMs: performance.now() - t0,
  };
}
