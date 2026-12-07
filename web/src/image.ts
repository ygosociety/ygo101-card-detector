// SPDX-License-Identifier: AGPL-3.0-or-later
// ImageBitmap -> RGB for the workers (the canvas resize doubles as the letterbox-size copy).
import type { Rgb } from "./postprocess.ts";

export function toRgb(bitmap: ImageBitmap, w = bitmap.width, h = bitmap.height): Rgb {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("no 2d context");
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(bitmap, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { width: w, height: h, data: rgb };
}
