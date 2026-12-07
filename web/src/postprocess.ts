// SPDX-License-Identifier: AGPL-3.0-or-later
// ygo101 card detector, browser port: the pure (no DOM, no ORT) steps of detector.py.
// Mirrors detector.detect(): YOLO OBB boxes -> perspective warp to 224x224 -> small-box blur
// -> ViT softmax -> rotation retry under 15 -> label parse -> resolve rule.
// Golden-tested against web/tools/client_ref.py (numpy) and the server PyTorch path.

export const MIN_RESOLVE_CONF = 15;
export const SMALL_BOX_PX = 90;
export const SMALL_BOX_MIN_PX = 55;
export const SMALL_BOX_CONF_SHARE = 0.4;
export const SMALL_BOX_BLUR = 1.5;
export const ROTATION_RETRY_CONF = 15;
export const YOLO_CONF = 0.25;
export const YOLO_IOU = 0.7;
export const YOLO_MAX_DET = 300;
export const IMGSZ = 640;
export const CROP = 224;

/** An RGB image, 3 bytes per pixel, row-major. */
export interface Rgb {
  width: number;
  height: number;
  data: Uint8Array | Uint8ClampedArray;
}

/** Oriented box in source-image pixels: centre, width, height, angle (radians). */
export interface Obb {
  cx: number;
  cy: number;
  w: number;
  h: number;
  angle: number;
  score: number;
}

export interface Letterbox {
  /** NCHW float32 [1,3,640,640], 0..1 */
  tensor: Float32Array;
  ratio: number;
  left: number;
  top: number;
}

/** Python round() for the .5 +- 0.1 cases ultralytics uses (banker's rounding). */
export function pyRound(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** Bilinear resize (pixel-centre aligned, like PIL BILINEAR for upscales and cv2 INTER_LINEAR). */
export function resizeBilinear(src: Rgb, w: number, h: number): Rgb {
  const out = new Uint8Array(w * h * 3);
  const sx = src.width / w;
  const sy = src.height / h;
  for (let y = 0; y < h; y++) {
    let fy = (y + 0.5) * sy - 0.5;
    if (fy < 0) fy = 0;
    const y0 = Math.min(Math.floor(fy), src.height - 1);
    const y1 = Math.min(y0 + 1, src.height - 1);
    const wy = fy - y0;
    for (let x = 0; x < w; x++) {
      let fx = (x + 0.5) * sx - 0.5;
      if (fx < 0) fx = 0;
      const x0 = Math.min(Math.floor(fx), src.width - 1);
      const x1 = Math.min(x0 + 1, src.width - 1);
      const wx = fx - x0;
      for (let c = 0; c < 3; c++) {
        const a = src.data[(y0 * src.width + x0) * 3 + c];
        const b = src.data[(y0 * src.width + x1) * 3 + c];
        const d = src.data[(y1 * src.width + x0) * 3 + c];
        const e = src.data[(y1 * src.width + x1) * 3 + c];
        out[(y * w + x) * 3 + c] = Math.round(a * (1 - wx) * (1 - wy) + b * wx * (1 - wy) + d * (1 - wx) * wy + e * wx * wy);
      }
    }
  }
  return { width: w, height: h, data: out };
}

/** ultralytics LetterBox(640, auto=False, center=True), pad 114, /255, NCHW. */
export function letterbox(img: Rgb, resized?: Rgb): Letterbox {
  const r = Math.min(IMGSZ / img.height, IMGSZ / img.width);
  const nw = pyRound(img.width * r);
  const nh = pyRound(img.height * r);
  const top = pyRound((IMGSZ - nh) / 2 - 0.1);
  const left = pyRound((IMGSZ - nw) / 2 - 0.1);
  const small = resized ?? resizeBilinear(img, nw, nh);
  const plane = IMGSZ * IMGSZ;
  const t = new Float32Array(3 * plane).fill(114 / 255);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      const s = (y * nw + x) * 3;
      const d = (y + top) * IMGSZ + (x + left);
      t[d] = small.data[s] / 255;
      t[plane + d] = small.data[s + 1] / 255;
      t[2 * plane + d] = small.data[s + 2] / 255;
    }
  }
  return { tensor: t, ratio: r, left, top };
}

function cov(b: Obb): [number, number, number] {
  const a = (b.w * b.w) / 12;
  const bb = (b.h * b.h) / 12;
  const cs = Math.cos(b.angle);
  const sn = Math.sin(b.angle);
  return [a * cs * cs + bb * sn * sn, a * sn * sn + bb * cs * cs, (a - bb) * cs * sn];
}

/** ultralytics batch_probiou for one pair. */
export function probiou(p: Obb, q: Obb, eps = 1e-7): number {
  const [a1, b1, c1] = cov(p);
  const [a2, b2, c2] = cov(q);
  const den = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps;
  const t1 = (((a1 + a2) * (p.cy - q.cy) ** 2 + (b1 + b2) * (p.cx - q.cx) ** 2) / den) * 0.25;
  const t2 = (((c1 + c2) * (q.cx - p.cx) * (p.cy - q.cy)) / den) * 0.5;
  const t3 =
    Math.log(
      ((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2) /
        (4 * Math.sqrt(Math.max(a1 * b1 - c1 * c1, 0) * Math.max(a2 * b2 - c2 * c2, 0)) + eps) +
        eps,
    ) * 0.5;
  const bd = Math.min(Math.max(t1 + t2 + t3, eps), 100);
  return 1 - Math.sqrt(1 - Math.exp(-bd) + eps);
}

/**
 * Decode YOLO11-OBB output [1, 6, N] (cx, cy, w, h, score, angle), score > 0.25, ultralytics
 * fast NMS (a box is dropped when ANY higher-scored box overlaps it by probiou >= 0.7), max 300,
 * then undo the letterbox.
 */
export function decodeObb(out: Float32Array, n: number, lb: Letterbox): Obb[] {
  const cand: Obb[] = [];
  for (let i = 0; i < n; i++) {
    const score = out[4 * n + i];
    if (score > YOLO_CONF) {
      cand.push({ cx: out[i], cy: out[n + i], w: out[2 * n + i], h: out[3 * n + i], angle: out[5 * n + i], score });
    }
  }
  cand.sort((a, b) => b.score - a.score);
  const keep: Obb[] = [];
  for (let j = 0; j < cand.length && keep.length < YOLO_MAX_DET; j++) {
    let suppressed = false;
    for (let i = 0; i < j; i++) {
      if (probiou(cand[i], cand[j]) >= YOLO_IOU) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) keep.push(cand[j]);
  }
  return keep.map((b) => ({
    ...b,
    cx: (b.cx - lb.left) / lb.ratio,
    cy: (b.cy - lb.top) / lb.ratio,
    w: b.w / lb.ratio,
    h: b.h / lb.ratio,
  }));
}

/** ultralytics xywhr2xyxyxyxy. */
export function corners(b: Obb): [number, number][] {
  const c = Math.cos(b.angle);
  const s = Math.sin(b.angle);
  const v1 = [(b.w / 2) * c, (b.w / 2) * s];
  const v2 = [(-b.h / 2) * s, (b.h / 2) * c];
  return [
    [b.cx + v1[0] + v2[0], b.cy + v1[1] + v2[1]],
    [b.cx + v1[0] - v2[0], b.cy + v1[1] - v2[1]],
    [b.cx - v1[0] - v2[0], b.cy - v1[1] - v2[1]],
    [b.cx - v1[0] + v2[0], b.cy - v1[1] + v2[1]],
  ];
}

function solve8(a: number[][], b: number[]): number[] {
  const n = 8;
  const m = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    [m[col], m[piv]] = [m[piv], m[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col] / m[col][col];
      for (let k = col; k <= n; k++) m[r][k] -= f * m[col][k];
    }
  }
  return m.map((row, i) => row[n] / row[i]);
}

/** 3x3 homography mapping src[i] -> dst[i] (row-major, h33 = 1). */
export function homography(src: [number, number][], dst: [number, number][]): number[] {
  const a: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    a.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  return [...solve8(a, b), 1];
}

const OUT_PTS: [number, number][] = [
  [CROP, CROP],
  [CROP, 0],
  [0, 0],
  [0, CROP],
];

/** cv2.getPerspectiveTransform(pts -> OUT_PTS) + warpPerspective(224x224, bilinear, border 0). */
export function warp(img: Rgb, pts: [number, number][]): Uint8Array {
  const h = homography(OUT_PTS, pts);
  const out = new Uint8Array(CROP * CROP * 3);
  const { width: W, height: H, data } = img;
  const px = (x: number, y: number, c: number) => (x >= 0 && x < W && y >= 0 && y < H ? data[(y * W + x) * 3 + c] : 0);
  for (let y = 0; y < CROP; y++) {
    for (let x = 0; x < CROP; x++) {
      const z = h[6] * x + h[7] * y + h[8];
      const sx = (h[0] * x + h[1] * y + h[2]) / z;
      const sy = (h[3] * x + h[4] * y + h[5]) / z;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      for (let c = 0; c < 3; c++) {
        const v =
          px(x0, y0, c) * (1 - fx) * (1 - fy) +
          px(x0 + 1, y0, c) * fx * (1 - fy) +
          px(x0, y0 + 1, c) * (1 - fx) * fy +
          px(x0 + 1, y0 + 1, c) * fx * fy;
        out[(y * CROP + x) * 3 + c] = Math.min(255, Math.max(0, Math.round(v)));
      }
    }
  }
  return out;
}

/** cv2.GaussianBlur(crop, (0,0), sigma) for a 224x224 RGB crop: kernel cvRound(sigma*6+1)|1, BORDER_REFLECT_101. */
export function gaussBlur(crop: Uint8Array, sigma = SMALL_BOX_BLUR, size = CROP): Uint8Array {
  const k = Math.round(sigma * 6 + 1) | 1;
  const r = k >> 1;
  const g = Array.from({ length: k }, (_, i) => Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)));
  const sum = g.reduce((a, b) => a + b, 0);
  for (let i = 0; i < k; i++) g[i] /= sum;
  const refl = (i: number) => (i < 0 ? -i : i >= size ? 2 * size - 2 - i : i);
  const tmp = new Float32Array(size * size * 3);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++)
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let i = 0; i < k; i++) v += g[i] * crop[(y * size + refl(x + i - r)) * 3 + c];
        tmp[(y * size + x) * 3 + c] = v;
      }
  const out = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++)
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let i = 0; i < k; i++) v += g[i] * tmp[(refl(y + i - r) * size + x) * 3 + c];
        out[(y * size + x) * 3 + c] = Math.min(255, Math.max(0, Math.round(v)));
      }
  return out;
}

/** Rotate a square RGB crop by 90 deg clockwise (k=1), 180 (k=2) or 90 counter-clockwise (k=3). */
export function rotate(crop: Uint8Array, k: 1 | 2 | 3, size = CROP): Uint8Array {
  const out = new Uint8Array(crop.length);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      let sx: number;
      let sy: number;
      if (k === 1) [sx, sy] = [y, size - 1 - x];
      else if (k === 2) [sx, sy] = [size - 1 - x, size - 1 - y];
      else [sx, sy] = [size - 1 - y, x];
      const d = (y * size + x) * 3;
      const s = (sy * size + sx) * 3;
      out[d] = crop[s];
      out[d + 1] = crop[s + 1];
      out[d + 2] = crop[s + 2];
    }
  return out;
}

/** ViT input for crops: NCHW float32, (x/255 - 0.5) / 0.5. */
export function vitInput(crops: Uint8Array[]): Float32Array {
  const plane = CROP * CROP;
  const t = new Float32Array(crops.length * 3 * plane);
  crops.forEach((crop, n) => {
    const base = n * 3 * plane;
    for (let i = 0; i < plane; i++) {
      t[base + i] = crop[i * 3] / 127.5 - 1;
      t[base + plane + i] = crop[i * 3 + 1] / 127.5 - 1;
      t[base + 2 * plane + i] = crop[i * 3 + 2] / 127.5 - 1;
    }
  });
  return t;
}

/** Top-1 softmax probability and index for each row of logits [n, classes]. */
export function top1(logits: Float32Array, n: number, classes: number): { p: number; idx: number }[] {
  const res: { p: number; idx: number }[] = [];
  for (let r = 0; r < n; r++) {
    const off = r * classes;
    let max = -Infinity;
    let idx = 0;
    for (let i = 0; i < classes; i++) if (logits[off + i] > max) [max, idx] = [logits[off + i], i];
    let sum = 0;
    for (let i = 0; i < classes; i++) sum += Math.exp(logits[off + i] - max);
    res.push({ p: 1 / sum, idx });
  }
  return res;
}

export function resolveFloor(minConf: number, boxPx: number): number {
  return boxPx >= SMALL_BOX_MIN_PX && boxPx < SMALL_BOX_PX ? minConf * SMALL_BOX_CONF_SHARE : minConf;
}

const ENTITIES: Record<string, string> = { amp: "&", lt: "<", gt: ">", quot: '"', "#39": "'", apos: "'" };

/** detector.parse_label: "Name-Words-<image_id>" -> ["Name Words", image_id]. */
export function parseLabel(label: string): [string, number | null] {
  const parts = label.split("-");
  const last = parts[parts.length - 1];
  const imageId = /^\d+$/.test(last) ? Number(last) : null;
  const name = (imageId !== null ? parts.slice(0, -1) : parts).join(" ").replace(/&(#?\w+);/g, (m, e) => ENTITIES[e] ?? m);
  return [name, imageId];
}

/** card_ids.IdMap.card_id */
export class IdMap {
  private readonly map: Map<number, number>;
  private readonly cardIds: Set<number>;
  constructor(raw: Record<string, number>) {
    this.map = new Map(Object.entries(raw).map(([k, v]) => [Number(k), v]));
    this.cardIds = new Set(this.map.values());
  }
  cardId(imageId: number | null): number | null {
    if (imageId === null) return null;
    if (this.map.size === 0) return imageId;
    const v = this.map.get(imageId);
    if (v !== undefined) return v;
    return this.cardIds.has(imageId) ? imageId : null;
  }
}
