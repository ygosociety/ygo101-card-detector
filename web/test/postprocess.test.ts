// SPDX-License-Identifier: AGPL-3.0-or-later
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  CROP,
  IdMap,
  corners,
  decodeObb,
  gaussBlur,
  homography,
  letterbox,
  parseLabel,
  probiou,
  pyRound,
  resolveFloor,
  rotate,
  top1,
  warp,
} from "../src/postprocess.ts";

test("pyRound rounds halves to even like Python", () => {
  assert.deepEqual([0.5, 1.5, 2.5, 2.4, 2.6, 79.9].map(pyRound), [0, 2, 2, 2, 3, 80]);
});

test("letterbox pads a landscape image top and bottom (ultralytics rule)", () => {
  const img = { width: 1280, height: 720, data: new Uint8Array(1280 * 720 * 3).fill(255) };
  const lb = letterbox(img);
  assert.equal(lb.ratio, 0.5);
  assert.equal(lb.left, 0);
  assert.equal(lb.top, 140);
  assert.ok(Math.abs(lb.tensor[0] - 114 / 255) < 1e-6); // pad row
  assert.equal(lb.tensor[140 * 640], 1); // first image row
});

test("probiou is ~1 for the same box and ~0 for far boxes", () => {
  const b = { cx: 100, cy: 100, w: 60, h: 90, angle: 0.3, score: 1 };
  assert.ok(probiou(b, b) > 0.99);
  assert.ok(probiou(b, { ...b, cx: 1000 }) < 0.01);
});

test("decodeObb keeps the best of two overlapping boxes and undoes the letterbox", () => {
  const n = 3;
  // rows: cx, cy, w, h, score, angle (column-major per anchor, like [1, 6, N])
  const rows = [
    [100, 102, 400],
    [100, 100, 400],
    [50, 50, 50],
    [80, 80, 80],
    [0.9, 0.8, 0.2],
    [0, 0, 0],
  ];
  const out = new Float32Array(rows.flat());
  const boxes = decodeObb(out, n, { tensor: new Float32Array(0), ratio: 0.5, left: 0, top: 10 });
  assert.equal(boxes.length, 1);
  assert.equal(boxes[0].cx, 200);
  assert.equal(boxes[0].cy, 180);
  assert.equal(boxes[0].h, 160);
});

test("corners follow xywhr2xyxyxyxy order", () => {
  const c = corners({ cx: 10, cy: 20, w: 4, h: 6, angle: 0, score: 1 });
  assert.deepEqual(c, [
    [12, 23],
    [12, 17],
    [8, 17],
    [8, 23],
  ]);
});

test("homography maps the four points", () => {
  const src: [number, number][] = [
    [0, 0],
    [10, 0],
    [10, 10],
    [0, 10],
  ];
  const dst: [number, number][] = [
    [3, 4],
    [20, 2],
    [25, 30],
    [1, 22],
  ];
  const h = homography(src, dst);
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const z = h[6] * x + h[7] * y + h[8];
    assert.ok(Math.abs((h[0] * x + h[1] * y + h[2]) / z - dst[i][0]) < 1e-9);
    assert.ok(Math.abs((h[3] * x + h[4] * y + h[5]) / z - dst[i][1]) < 1e-9);
  }
});

test("warp keeps an axis-aligned box upright", () => {
  // corners() order for angle 0 maps the box's bottom-right to (224,224): the crop is upright.
  const W = 300;
  const H = 400;
  const data = new Uint8Array(W * H * 3);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) data[(y * W + x) * 3] = y < 200 ? 200 : 20;
  const crop = warp({ width: W, height: H, data }, corners({ cx: 150, cy: 200, w: 224, h: 224, angle: 0, score: 1 }));
  assert.equal(crop[(10 * CROP + 100) * 3], 200); // top of the crop = top of the image
  assert.equal(crop[(200 * CROP + 100) * 3], 20);
});

test("rotate four times is the identity; blur keeps a flat image flat", () => {
  const c = new Uint8Array(CROP * CROP * 3).map((_, i) => i % 251);
  assert.deepEqual(rotate(rotate(rotate(rotate(c, 1), 1), 1), 1), c);
  assert.deepEqual(rotate(rotate(c, 1), 3), c);
  const flat = new Uint8Array(CROP * CROP * 3).fill(77);
  assert.deepEqual(gaussBlur(flat), flat);
});

test("top1 is the softmax max", () => {
  const r = top1(new Float32Array([0, 0, Math.log(2), 5, 0, 0]), 2, 3);
  assert.equal(r[0].idx, 2);
  assert.ok(Math.abs(r[0].p - 0.5) < 1e-6);
  assert.equal(r[1].idx, 0);
});

test("labels, id map and resolve floor match detector.py", () => {
  assert.deepEqual(parseLabel("The-Fallen-&amp;-The-Virtuous-12345"), ["The Fallen & The Virtuous", 12345]);
  assert.deepEqual(parseLabel("No-Id"), ["No Id", null]);
  const m = new IdMap({ "46986414": 46986414, "36996508": 46986414 });
  assert.equal(m.cardId(36996508), 46986414);
  assert.equal(m.cardId(46986414), 46986414);
  assert.equal(m.cardId(1), null);
  assert.equal(new IdMap({}).cardId(7), 7);
  assert.equal(resolveFloor(15, 60), 6);
  assert.equal(resolveFloor(15, 40), 15);
  assert.equal(resolveFloor(15, 120), 15);
});
