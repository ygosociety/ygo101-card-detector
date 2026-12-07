// SPDX-License-Identifier: AGPL-3.0-or-later
import assert from "node:assert/strict";
import { test } from "node:test";
import { timedWarmup, warmVit } from "../src/warmup.ts";

test("timedWarmup: a slow first run (shader compile) is not timed, only the warm second run", async () => {
  let clock = 0;
  let runs = 0;
  const order: string[] = [];
  // first run "takes" 5000 ms (WebGPU compile), later runs 40 ms
  const run = async () => { order.push("run"); clock += runs++ === 0 ? 5000 : 40; };
  const vit = async () => { order.push("vit"); clock += 3000; };
  const ms = await timedWarmup(run, [vit], () => clock);
  assert.equal(ms, 40);
  assert.deepEqual(order, ["run", "vit", "run"]);
  assert.ok(ms <= 1500, "a fast GPU is not marked too weak by its first compile");
});

test("timedWarmup: a really slow device still reports its slow warm run", async () => {
  let clock = 0;
  const ms = await timedWarmup(async () => { clock += 2500; }, [], () => clock);
  assert.equal(ms, 2500);
});

test("warmVit runs one blank 1x3x224x224 crop through the ViT", async () => {
  const seen: number[][] = [];
  const ort = { Tensor: function (this: Record<string, unknown>, type: string, data: unknown, dims: number[]) { Object.assign(this, { type, data, dims }); } };
  const session = { run: async (feeds: { pixel_values: { dims: number[] } }) => { seen.push(feeds.pixel_values.dims); return { logits: {} }; } };
  await warmVit(ort as never, session as never);
  assert.deepEqual(seen, [[1, 3, 224, 224]]);
});
