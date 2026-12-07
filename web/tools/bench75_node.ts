// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 (C) in Node with onnxruntime-web's WASM backend.
// usage: node --experimental-strip-types tools/bench75_node.ts <ort.node.min.mjs> <opts.json> <out.json> [threads]
// opts.json = BenchOpts (bench_core.ts) with absolute paths; ep is forced to "wasm".
import { readFileSync, writeFileSync } from "node:fs";
import { runBench, type BenchOpts } from "./bench_core.ts";

const [ortPath, optsPath, outPath, threads = "1"] = process.argv.slice(2);
const ort = await import(ortPath);
ort.env.wasm.numThreads = Number(threads);
const o: BenchOpts = { ...JSON.parse(readFileSync(optsPath, "utf8")), ep: "wasm" };
let peak = 0;
const mem = () => { peak = Math.max(peak, process.memoryUsage().rss); return peak / 2 ** 20; };
const res = await runBench(ort, o, async (p) => new Uint8Array(readFileSync(p)), mem, (s) => console.log(s));
writeFileSync(outPath, JSON.stringify({ runtime: `node ${process.version} onnxruntime-web wasm`, peak_rss_mb: mem(), ...res }, null, 1));
console.log("peak rss MB", Math.round(mem()));
