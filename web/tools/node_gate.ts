// SPDX-License-Identifier: AGPL-3.0-or-later
// Runs the browser port (src/detector.ts) with onnxruntime-web's WASM backend in Node, on raw
// RGB images from dump_rgb.py. Output has the same shape as client_ref.py, for gate.py.
//
// usage: node --experimental-strip-types tools/node_gate.ts <ort.node.min.mjs> <yolo.onnx> <vit.onnx>
//          <labels.json> <id_map.json> <rgb_dir> <out.json> [threads]
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { CardDetector } from "../src/detector.ts";
import { IdMap } from "../src/postprocess.ts";

const [ortPath, yoloPath, vitPath, labelsPath, idMapPath, rgbDir, outPath, threads = "1"] = process.argv.slice(2);
const ort = await import(ortPath);
ort.env.wasm.numThreads = Number(threads);
const opts = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
let t = performance.now();
const yolo = await ort.InferenceSession.create(readFileSync(yoloPath), opts);
const vit = await ort.InferenceSession.create(readFileSync(vitPath), opts);
const labels = JSON.parse(readFileSync(labelsPath, "utf8"));
const det = new CardDetector(ort, yolo, vit, labels, new IdMap(JSON.parse(readFileSync(idMapPath, "utf8"))));
const loadS = (performance.now() - t) / 1000;
const index: Record<string, [number, number]> = JSON.parse(readFileSync(join(rgbDir, "index.json"), "utf8"));
const load = (f: string) => ({ width: index[f][0], height: index[f][1], data: new Uint8Array(readFileSync(join(rgbDir, f + ".rgb"))) });
const files = Object.keys(index).sort();
await det.detect(load(files[0]));
const images: Record<string, unknown> = {};
let peak = 0;
for (const f of files) {
  const img = load(f);
  t = performance.now();
  const cards = await det.detect(img);
  const ms = performance.now() - t;
  peak = Math.max(peak, process.memoryUsage().rss);
  images[f] = { ms, cards };
  console.log(f, cards.length, Math.round(ms));
}
writeFileSync(outPath, JSON.stringify({ yolo: yoloPath.split("/").pop(), vit: "ort-web-wasm:" + vitPath.split("/").pop(), threads: Number(threads), load_s: loadS, max_rss_mb: peak / 2 ** 20, images }, null, 1));
console.log("max rss MB", peak / 2 ** 20);
