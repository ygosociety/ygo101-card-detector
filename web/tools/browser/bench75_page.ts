// SPDX-License-Identifier: AGPL-3.0-or-later
// Browser side of T324 (C): bundled by run_bench75.mjs (esbuild), served on 127.0.0.1.
// @ts-ignore served next to the page
import * as ort from "/ort/ort.webgpu.bundle.min.mjs";
import { runBench, type BenchOpts } from "../bench_core.ts";

declare global { interface Window { __done?: unknown; __log: string[] } }
window.__log = [];
const o: BenchOpts = await (await fetch("/opts.json")).json();
ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = 1;
const get = async (p: string) => new Uint8Array(await (await fetch("/f/" + encodeURIComponent(p))).arrayBuffer());
const heap = () => ((performance as unknown as { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? 0) / 2 ** 20;
try {
  const adapter = await (navigator as unknown as { gpu?: { requestAdapter(): Promise<{ info?: Record<string, unknown> } | null> } }).gpu?.requestAdapter();
  const res = await runBench(ort, o, get, heap, (s) => { window.__log.push(s); console.log(s); });
  const i = (adapter?.info ?? {}) as Record<string, unknown>;
  window.__done = { adapter: adapter ? { vendor: i.vendor, architecture: i.architecture, isFallbackAdapter: i.isFallbackAdapter } : null, ...res };
} catch (e) {
  window.__done = { error: String(e), stack: (e as Error).stack };
}
