// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 variant (B) in TypeScript, for the WASM / WebGPU timings: YOLO boxes (conf 0.7, NMS 0.5) +
// 256-bit perceptual hash of the art region, Hamming match per frame type. Same steps as
// tools/arthash.py (the accuracy reference). Own code; no GetDeck code.
import type { InferenceSession, Tensor } from "onnxruntime-web";
import { IMGSZ, corners, homography, letterbox, probiou, type Obb, type Rgb } from "../src/postprocess.ts";

const A = 128;
const ART: Record<0 | 1, [number, number, number, number]> = {
  0: [16 / 130, 34 / 186, 114 / 130, 131 / 186],
  1: [26 / 405, 106 / 591, 379 / 405, 367 / 591],
};
const SHIFTS: [number, number][] = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]];
export const HASH_CONF = 0.7;
export const HASH_IOU = 0.5;
export const MAX_DIST = 80;

const D32 = (() => {
  const m = new Float64Array(16 * 32);
  for (let k = 0; k < 16; k++)
    for (let i = 0; i < 32; i++) m[k * 32 + i] = Math.cos((Math.PI * (2 * i + 1) * k) / 64) * Math.sqrt(2 / 32) * (k === 0 ? Math.SQRT1_2 : 1);
  return m;
})();

/** grey 32x32 (Float64Array) -> 256-bit hash as 8 x u32 (bit i of 64-bit word w = bit (i%32) of u32 2w+(i>>5)). */
function hash32(g: Float64Array, out: Uint32Array, o: number): void {
  const t = new Float64Array(16 * 32); // D @ g
  for (let k = 0; k < 16; k++)
    for (let j = 0; j < 32; j++) {
      let s = 0;
      for (let i = 0; i < 32; i++) s += D32[k * 32 + i] * g[i * 32 + j];
      t[k * 32 + j] = s;
    }
  const c = new Float64Array(256); // (D g) D^T
  for (let k = 0; k < 16; k++)
    for (let l = 0; l < 16; l++) {
      let s = 0;
      for (let j = 0; j < 32; j++) s += t[k * 32 + j] * D32[l * 32 + j];
      c[k * 16 + l] = s;
    }
  const sorted = Array.from(c.subarray(1)).sort((a, b) => a - b);
  const med = sorted[127]; // 255 values: the middle one, as np.median
  for (let w = 0; w < 8; w++) out[o + w] = 0;
  for (let i = 0; i < 256; i++) if (c[i] > med) out[o + (i >> 5)] |= 1 << (i & 31);
}

function popcnt(x: number): number {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

/** 10 hashes (2 upright orientations x 5 shifts) of the art region of layout `frame`. */
export function artHashes(img: Rgb, pts: [number, number][], frame: 0 | 1): Uint32Array {
  const [br, tr, tl, bl] = pts;
  const dist = (p: number[], q: number[]) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  const wTop = dist(tr, tl);
  const hLeft = dist(bl, tl);
  const quads = hLeft >= wTop ? [[tl, tr, br, bl], [br, bl, tl, tr]] : [[bl, tl, tr, br], [tr, br, bl, tl]];
  const [x0, y0, x1, y1] = ART[frame];
  const span = Math.max(wTop, hLeft) * Math.max(x1 - x0, y1 - y0);
  const s = Math.max(1, Math.ceil(span / A));
  const n = (A + 2) * s;
  const P = A + 2;
  const { width: W, height: H, data } = img;
  const out = new Uint32Array(8 * quads.length * SHIFTS.length);
  const grey = new Float64Array(P * P);
  const g32 = new Float64Array(32 * 32);
  let o = 0;
  for (const q of quads) {
    const hm = homography([[0, 0], [1, 0], [1, 1], [0, 1]], q as [number, number][]);
    grey.fill(0);
    for (let yy = 0; yy < n; yy++) {
      const v = y0 + (((yy + 0.5) / s - 1) / A) * (y1 - y0);
      for (let xx = 0; xx < n; xx++) {
        const u = x0 + (((xx + 0.5) / s - 1) / A) * (x1 - x0);
        const z = hm[6] * u + hm[7] * v + hm[8];
        let sx = (hm[0] * u + hm[1] * v + hm[2]) / z - 0.5;
        let sy = (hm[3] * u + hm[4] * v + hm[5]) / z - 0.5;
        sx = Math.min(Math.max(sx, 0), W - 1.001);
        sy = Math.min(Math.max(sy, 0), H - 1.001);
        const xi = Math.floor(sx);
        const yi = Math.floor(sy);
        const fx = sx - xi;
        const fy = sy - yi;
        const i00 = (yi * W + xi) * 3;
        const i10 = i00 + 3;
        const i01 = i00 + W * 3;
        const i11 = i01 + 3;
        const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
        const r = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
        const g = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
        const b = data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11;
        grey[Math.floor(yy / s) * P + Math.floor(xx / s)] += (r * 0.299 + g * 0.587 + b * 0.114) / (s * s);
      }
    }
    for (const [dx, dy] of SHIFTS) {
      g32.fill(0);
      for (let y = 0; y < A; y++) for (let x = 0; x < A; x++) g32[(y >> 2) * 32 + (x >> 2)] += grey[(1 + dy + y) * P + 1 + dx + x] / 16;
      hash32(g32, out, o);
      o += 8;
    }
  }
  return out;
}

export interface HashIndex {
  /** n x 8 u32 */
  h: Uint32Array;
  pendulum: Uint8Array;
  names: string[];
  cardIds: number[];
  imageIds: number[];
}

export function loadIndex(bin: ArrayBuffer, meta: { pendulum: number[]; names: string[]; card_ids: number[]; image_ids: number[] }): HashIndex {
  return { h: new Uint32Array(bin), pendulum: Uint8Array.from(meta.pendulum), names: meta.names, cardIds: meta.card_ids, imageIds: meta.image_ids };
}

function decode(out: Float32Array, n: number, lb: { ratio: number; left: number; top: number }): Obb[] {
  const cand: Obb[] = [];
  for (let i = 0; i < n; i++) {
    const score = out[4 * n + i];
    if (score > HASH_CONF) cand.push({ cx: out[i], cy: out[n + i], w: out[2 * n + i], h: out[3 * n + i], angle: out[5 * n + i], score });
  }
  cand.sort((a, b) => b.score - a.score);
  const keep: Obb[] = [];
  for (let j = 0; j < cand.length && keep.length < 300; j++) {
    let sup = false;
    for (let i = 0; i < j && !sup; i++) sup = probiou(cand[i], cand[j]) >= HASH_IOU;
    if (!sup) keep.push(cand[j]);
  }
  return keep.map((b) => ({ ...b, cx: (b.cx - lb.left) / lb.ratio, cy: (b.cy - lb.top) / lb.ratio, w: b.w / lb.ratio, h: b.h / lb.ratio }));
}

type Ort = typeof import("onnxruntime-web");

/** `resized`: the letterbox-size copy (the browser worker makes it with an OffscreenCanvas; the bench passes PIL's). */
export async function detectHash(ort: Ort, yolo: InferenceSession, idx: HashIndex, img: Rgb, t?: { yolo: number; hash: number }, resized?: Rgb) {
  const t0 = performance.now();
  const lb = letterbox(img, resized);
  const x = new ort.Tensor("float32", lb.tensor, [1, 3, IMGSZ, IMGSZ]);
  const out = (await yolo.run({ images: x })).output0 as Tensor;
  const boxes = decode(out.data as Float32Array, out.dims[2], lb);
  const t1 = performance.now();
  const n = idx.pendulum.length;
  const cards = boxes.map((b) => {
    const pts = corners(b);
    let best = 1 << 30, bi = -1, second = 1 << 30;
    for (const f of [0, 1] as const) {
      const q = artHashes(img, pts, f);
      const m = q.length / 8;
      for (let k = 0; k < n; k++) {
        if (idx.pendulum[k] !== f) continue;
        const r = k * 8;
        let dk = 1 << 30;
        for (let j = 0; j < m; j++) {
          const o = j * 8;
          let d = 0;
          for (let w = 0; w < 8 && d < dk; w++) d += popcnt(q[o + w] ^ idx.h[r + w]);
          if (d < dk) dk = d;
        }
        // best, and the best distance of a DIFFERENT card (alt arts of the best card don't count)
        if (dk < best) {
          if (bi < 0 || idx.cardIds[k] !== idx.cardIds[bi]) second = best;
          best = dk; bi = k;
        } else if (dk < second && idx.cardIds[k] !== idx.cardIds[bi]) second = dk;
      }
    }
    return { name: idx.names[bi], card_id: idx.cardIds[bi], image_id: idx.imageIds[bi], dist: best, second, margin: second - best, conf: 100 * (1 - best / 256), box_px: Math.max(b.w, b.h), resolved: best <= MAX_DIST };
  });
  if (t) { t.yolo = t1 - t0; t.hash = performance.now() - t1; }
  return Object.assign(cards, { boxes });
}
