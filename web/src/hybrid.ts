// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 variant (C), hybrid: art hash on every card, the 8-bit ViT only on ambiguous cards
// (dist > D or margin to the best different card < M). Same steps as tools/hybrid.py.
import type { InferenceSession, Tensor } from "onnxruntime-web";
import {
  CROP, IdMap, MIN_RESOLVE_CONF, ROTATION_RETRY_CONF, SMALL_BOX_BLUR, SMALL_BOX_PX,
  corners, gaussBlur, parseLabel, resolveFloor, rotate, top1, vitInput, warp, type Rgb,
} from "./postprocess.ts";
import { detectHash, type HashIndex } from "./arthash.ts";

type Ort = typeof import("onnxruntime-web");

/** Defaults measured on the T324 gate set (6.6 % of cards sent to the ViT). */
export const HYBRID_D = 88;
export const HYBRID_M = 8;

/** A card goes to the ViT when its art hash is far (dist > D) or ambiguous (margin to the best other card < M). */
export function needsVit(c: { dist: number; margin: number }, D = HYBRID_D, M = HYBRID_M): boolean {
  return c.dist > D || c.margin < M;
}

export interface Vit { session: InferenceSession; labels: string[]; idMap: IdMap; batch: number }

async function classify(ort: Ort, vit: Vit, crops: Uint8Array[]) {
  const res: { p: number; idx: number }[] = [];
  for (let i = 0; i < crops.length; i += vit.batch) {
    const chunk = crops.slice(i, i + vit.batch);
    const x = new ort.Tensor("float32", vitInput(chunk), [chunk.length, 3, CROP, CROP]);
    const out = (await vit.session.run({ pixel_values: x })).logits as Tensor;
    res.push(...top1(out.data as Float32Array, chunk.length, vit.labels.length));
    x.dispose?.();
    out.dispose?.();
  }
  return res;
}

export async function detectHybrid(ort: Ort, yolo: InferenceSession, idx: HashIndex, vit: Vit, img: Rgb, D = HYBRID_D, M = HYBRID_M,
  t?: { yolo: number; hash: number; vit: number; sent: number }, resized?: Rgb) {
  const tt = { yolo: 0, hash: 0 };
  const cards = await detectHash(ort, yolo, idx, img, tt, resized);
  const t2 = performance.now();
  const sent = cards.flatMap((c, i) => (needsVit(c, D, M) ? [i] : []));
  const heights = sent.map((i) => cards[i].box_px);
  const crops = sent.map((i, j) => {
    const c = warp(img, corners(cards.boxes[i]));
    return heights[j] < SMALL_BOX_PX ? gaussBlur(c, SMALL_BOX_BLUR) : c;
  });
  const best = await classify(ort, vit, crops);
  const retry = best.flatMap((b, j) => (b.p * 100 < resolveFloor(ROTATION_RETRY_CONF, heights[j]) ? [j] : []));
  if (retry.length) {
    const pr = await classify(ort, vit, retry.flatMap((j) => ([1, 2, 3] as const).map((k) => rotate(crops[j], k))));
    retry.forEach((j, r) => { for (let k = 0; k < 3; k++) if (pr[r * 3 + k].p > best[j].p) best[j] = pr[r * 3 + k]; });
  }
  const out = cards.map((c, i) => ({ ...c, corners: corners(cards.boxes[i]), resolved: true, via: "hash" }));
  sent.forEach((i, j) => {
    const [name, imageId] = parseLabel(vit.labels[best[j].idx]);
    const cardId = vit.idMap.cardId(imageId);
    const conf = best[j].p * 100;
    out[i] = { ...out[i], name, card_id: cardId as number, image_id: imageId as number, conf, via: "vit",
      resolved: cardId !== null && cardId > 0 && conf >= resolveFloor(MIN_RESOLVE_CONF, heights[j]) };
  });
  if (t) { t.yolo = tt.yolo; t.hash = tt.hash; t.vit = performance.now() - t2; t.sent = sent.length; }
  return out;
}
