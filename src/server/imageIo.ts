import jpeg from "jpeg-js";
import { PNG } from "pngjs";
import type { RgbaFrame } from "../cv/types.js";

/** Decode a PNG or JPEG file buffer into an RGBA frame. */
export function decodeImageBuffer(buf: Buffer): RgbaFrame {
  // Check PNG magic bytes: 89 50 4E 47
  if (
    buf.length >= 8 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47
  ) {
    const parsed = PNG.sync.read(buf);
    return {
      width: parsed.width,
      height: parsed.height,
      data: new Uint8Array(parsed.data),
    };
  }

  // Fallback to JPEG (FF D8)
  const decoded = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
  return {
    width: decoded.width,
    height: decoded.height,
    data: new Uint8Array(decoded.data),
  };
}

/** Decode a grayscale PNG buffer into { width, height, binary01Pixels }. */
export function decodeGrayscalePngMask(buf: Buffer): {
  width: number;
  height: number;
  pixels: number[];
} {
  const parsed = PNG.sync.read(buf);
  const { width, height, data } = parsed;
  const pixels = new Array<number>(width * height);
  for (let i = 0; i < width * height; i++) {
    const r = data[i * 4];
    pixels[i] = r > 127 ? 1 : 0;
  }
  return { width, height, pixels };
}

/** Encode a binary mask (0/1 or 0/255 values) into a crisp grayscale PNG Buffer. */
export function encodeMaskToPng(width: number, height: number, pixels: number[] | Uint8Array): Buffer {
  const png = new PNG({ width, height });
  for (let i = 0; i < width * height; i++) {
    const v = pixels[i] > 0 ? 255 : 0;
    const p = i * 4;
    png.data[p] = v;
    png.data[p + 1] = v;
    png.data[p + 2] = v;
    png.data[p + 3] = 255;
  }
  return PNG.sync.write(png);
}
