// SPDX-License-Identifier: AGPL-3.0-or-later
// Warm-up timing for the workers. The FIRST run of a session pays one-time costs (WebGPU shader
// compile, pipeline creation, buffer allocation) that can take seconds on a fast GPU and say
// nothing about the steady speed. So: one untimed run (plus any extra untimed warm-ups, e.g. one
// ViT crop that a blank image never reaches), then the timed run the page compares to its limit.

import type { InferenceSession } from "onnxruntime-web";
import { CROP } from "./postprocess.ts";

type Ort = typeof import("onnxruntime-web");

/** One blank 224x224 crop through the ViT (untimed warm-up; its shaders compile here, not on the first scan). */
export async function warmVit(ort: Ort, vit: InferenceSession): Promise<void> {
  const x = new ort.Tensor("float32", new Float32Array(3 * CROP * CROP), [1, 3, CROP, CROP]);
  const out = await vit.run({ pixel_values: x });
  x.dispose?.();
  for (const v of Object.values(out)) v.dispose?.();
}

/** Runs `run` once untimed (and each of `extra`), then returns the ms of a second, timed `run`. */
export async function timedWarmup(
  run: () => Promise<unknown>,
  extra: (() => Promise<unknown>)[] = [],
  now: () => number = () => performance.now(),
): Promise<number> {
  await run();
  for (const x of extra) await x();
  const t = now();
  await run();
  return now() - t;
}
