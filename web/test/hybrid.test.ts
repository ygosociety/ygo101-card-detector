// SPDX-License-Identifier: AGPL-3.0-or-later
import assert from "node:assert/strict";
import { test } from "node:test";
import { artHashes, detectHash, loadIndex } from "../src/arthash.ts";
import { HYBRID_D, HYBRID_M, detectHybrid, needsVit } from "../src/hybrid.ts";
import { IdMap, letterbox, type Rgb } from "../src/postprocess.ts";

/** A card-shaped test picture: smooth random blobs, different per seed. */
function card(seed: number, w = 200, h = 290): Rgb {
  const data = new Uint8Array(w * h * 3);
  let s = seed;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  const blobs = Array.from({ length: 12 }, () => [rnd() * w, rnd() * h, 10 + rnd() * 40, rnd() * 255, rnd() * 255, rnd() * 255]);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      let r = 40, g = 40, b = 40;
      for (const [bx, by, br, cr, cg, cb] of blobs) {
        const k = Math.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * br * br));
        r += cr * k; g += cg * k; b += cb * k;
      }
      const i = (y * w + x) * 3;
      data[i] = Math.min(255, r); data[i + 1] = Math.min(255, g); data[i + 2] = Math.min(255, b);
    }
  return { width: w, height: h, data };
}

const full = (img: Rgb): [number, number][] => [[img.width, img.height], [img.width, 0], [0, 0], [0, img.height]];

/** Index of the given cards (first art hash = 0 deg, no shift), all normal frames. */
function index(cards: Rgb[]) {
  const h = new Uint32Array(cards.length * 8);
  cards.forEach((c, k) => h.set(artHashes(c, full(c), 0).subarray(0, 8), k * 8));
  return loadIndex(h.buffer, {
    pendulum: cards.map(() => 0), names: cards.map((_, k) => `Card ${k}`), card_ids: cards.map((_, k) => 1000 + k), image_ids: cards.map((_, k) => 1000 + k),
  });
}

/** Fake onnxruntime + YOLO: one box covering the whole picture, score 0.9. */
function fakeOrt(img: Rgb) {
  const lb = letterbox(img);
  const n = 1;
  const out = new Float32Array(6 * n);
  out.set([(img.width / 2) * lb.ratio + lb.left, (img.height / 2) * lb.ratio + lb.top, img.width * lb.ratio, img.height * lb.ratio, 0.9, 0]);
  const ort = { Tensor: function (this: Record<string, unknown>, type: string, data: unknown, dims: number[]) { Object.assign(this, { type, data, dims }); } };
  const yolo = { run: async () => ({ output0: { data: out, dims: [1, 6, n] } }) };
  return { ort: ort as never, yolo: yolo as never };
}

test("needsVit: far or ambiguous hashes go to the ViT, clear ones do not", () => {
  assert.equal(needsVit({ dist: 20, margin: 60 }), false);
  assert.equal(needsVit({ dist: HYBRID_D + 1, margin: 60 }), true);
  assert.equal(needsVit({ dist: 20, margin: HYBRID_M - 1 }), true);
  assert.equal(needsVit({ dist: HYBRID_D, margin: HYBRID_M }), false);
});

test("artHashes gives 10 hashes (2 orientations x 5 shifts) that differ between pictures", () => {
  const a = artHashes(card(1), full(card(1)), 0);
  assert.equal(a.length, 80);
  assert.deepEqual(artHashes(card(1), full(card(1)), 0), a); // deterministic
  assert.notDeepEqual(artHashes(card(2), full(card(2)), 0).subarray(0, 8), a.subarray(0, 8));
});

test("detectHash names the indexed card with distance 0 and a clear margin", async () => {
  const cards = [card(1), card(2), card(3)];
  const { ort, yolo } = fakeOrt(cards[1]);
  const found = await detectHash(ort, yolo, index(cards), cards[1]);
  assert.equal(found.length, 1);
  assert.equal(found[0].card_id, 1001);
  assert.equal(found[0].dist, 0);
  assert.ok(found[0].margin > 40, `margin ${found[0].margin}`);
  assert.equal(needsVit(found[0]), false);
});

test("detectHybrid sends a card missing from the index to the ViT and uses its answer", async () => {
  const cards = [card(1), card(2), card(3)];
  const unknown = card(9);
  const { ort, yolo } = fakeOrt(unknown);
  let vitCrops = 0;
  const session = {
    run: async (feeds: { pixel_values: { dims: number[] } }) => {
      const n = feeds.pixel_values.dims[0];
      vitCrops += n;
      const logits = new Float32Array(n * 2);
      for (let i = 0; i < n; i++) logits.set([0, 10], i * 2); // label 1 wins
      return { logits: { data: logits } };
    },
  };
  const vit = { session: session as never, labels: ["Card-A-5000", "Card-B-5001"], idMap: new IdMap({}), batch: 8 };
  const t = { yolo: 0, hash: 0, vit: 0, sent: 0 };
  const out = await detectHybrid(ort, yolo, index(cards), vit, unknown, HYBRID_D, HYBRID_M, t);
  assert.equal(t.sent, 1);
  assert.equal(vitCrops, 1); // confident ViT: no rotation retry
  assert.equal(out[0].via, "vit");
  assert.equal(out[0].card_id, 5001);
  assert.equal(out[0].name, "Card B");
});
