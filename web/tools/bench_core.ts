// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 (C): time (A) YOLO + 8-bit ViT and (B) YOLO + art hash on whole deck screenshots, with any
// onnxruntime-web build (Node WASM, or the browser with WebGPU). Shared by bench75_node.ts and
// browser/bench75_page.ts.
import { CardDetector } from "../src/detector.ts";
import { IdMap, pyRound, type Rgb } from "../src/postprocess.ts";
import { detectHash, loadIndex, type HashIndex } from "../src/arthash.ts";
import { detectHybrid } from "../src/hybrid.ts";

type Ort = typeof import("onnxruntime-web");

export interface BenchOpts {
  ep: "wasm" | "webgpu";
  yolo: string;
  vit: string;
  labels: string;
  idMap: string;
  hashBin: string;
  hashMeta: string;
  rgbIndex: string;
  rgbDir: string;
  files: string[];
  reps: number;
  /** load <rgbDir>/<file>.lb.rgb (PIL BILINEAR letterbox-size copy, like the worker's canvas resize) */
  resized?: boolean;
  variants: ("A" | "B" | "C")[];
  /** C: send to the ViT when dist > hybridD or margin < hybridM */
  hybridD?: number;
  hybridM?: number;
}

const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

export async function runBench(ort: Ort, o: BenchOpts, get: (p: string) => Promise<Uint8Array>, mem: () => number, log: (s: string) => void) {
  const so = { executionProviders: [o.ep], graphOptimizationLevel: "all" } as const;
  const text = async (p: string) => new TextDecoder().decode(await get(p));
  const res: Record<string, unknown> = { ep: o.ep, threads: ort.env.wasm.numThreads };
  let t = performance.now();
  const yolo = await ort.InferenceSession.create(await get(o.yolo), so);
  res.yolo_load_ms = performance.now() - t;
  const index: Record<string, [number, number]> = JSON.parse(await text(o.rgbIndex));
  const imgs: Record<string, Rgb> = {};
  const small: Record<string, Rgb | undefined> = {};
  for (const f of o.files) {
    const [w, h] = index[f];
    imgs[f] = { width: w, height: h, data: await get(`${o.rgbDir}/${f}.rgb`) };
    const r = Math.min(640 / h, 640 / w);
    if (o.resized) small[f] = { width: pyRound(w * r), height: pyRound(h * r), data: await get(`${o.rgbDir}/${f}.lb.rgb`) };
  }
  const out: Record<string, unknown> = {};
  let idx: HashIndex | null = null;
  if (o.variants.includes("B") || o.variants.includes("C")) {
    t = performance.now();
    const bin = await get(o.hashBin);
    idx = loadIndex(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer, JSON.parse(await text(o.hashMeta)));
    res.hash_load_ms = performance.now() - t;
  }
  if (o.variants.includes("B") && idx) {
    for (const f of o.files) {
      await detectHash(ort, yolo, idx, imgs[f], undefined, small[f]); // warm-up
      const ms: number[] = [], ym: number[] = [], hm: number[] = [];
      let cards: unknown[] = [];
      for (let r = 0; r < o.reps; r++) {
        const tt = { yolo: 0, hash: 0 };
        const t0 = performance.now();
        cards = await detectHash(ort, yolo, idx, imgs[f], tt, small[f]);
        ms.push(performance.now() - t0); ym.push(tt.yolo); hm.push(tt.hash);
      }
      out[`B:${f}`] = { ms: median(ms), all_ms: ms, yolo_ms: median(ym), hash_ms: median(hm), mem_mb: mem(), cards };
      log(`B ${f} n=${cards.length} median ${Math.round(median(ms))} ms (yolo ${Math.round(median(ym))}, hash ${Math.round(median(hm))})`);
    }
  }
  if (o.variants.includes("A")) {
    t = performance.now();
    const vit = await ort.InferenceSession.create(await get(o.vit), so);
    res.vit_load_ms = performance.now() - t;
    const det = new CardDetector(ort, yolo, vit, JSON.parse(await text(o.labels)), new IdMap(JSON.parse(await text(o.idMap))));
    for (const f of o.files) {
      await det.detect(imgs[f], small[f]); // warm-up
      const ms: number[] = [];
      let cards: unknown[] = [];
      for (let r = 0; r < o.reps; r++) {
        const t0 = performance.now();
        cards = await det.detect(imgs[f], small[f]);
        ms.push(performance.now() - t0);
      }
      out[`A:${f}`] = { ms: median(ms), all_ms: ms, mem_mb: mem(), cards };
      log(`A ${f} n=${cards.length} median ${Math.round(median(ms))} ms`);
    }
  }
  if (o.variants.includes("C") && idx) {
    t = performance.now();
    const session = await ort.InferenceSession.create(await get(o.vit), so);
    res.vit_load_ms = performance.now() - t;
    const vit = { session, labels: JSON.parse(await text(o.labels)), idMap: new IdMap(JSON.parse(await text(o.idMap))), batch: 8 };
    const D = o.hybridD ?? 88, M = o.hybridM ?? 8;
    res.hybrid = { D, M };
    for (const f of o.files) {
      await detectHybrid(ort, yolo, idx, vit, imgs[f], D, M, undefined, small[f]); // warm-up
      const ms: number[] = [], vm: number[] = [];
      let cards: unknown[] = [];
      let sent = 0;
      for (let r = 0; r < o.reps; r++) {
        const tt = { yolo: 0, hash: 0, vit: 0, sent: 0 };
        const t0 = performance.now();
        cards = await detectHybrid(ort, yolo, idx, vit, imgs[f], D, M, tt, small[f]);
        ms.push(performance.now() - t0); vm.push(tt.vit); sent = tt.sent;
      }
      out[`C:${f}`] = { ms: median(ms), all_ms: ms, vit_ms: median(vm), sent, mem_mb: mem(), cards };
      log(`C ${f} n=${cards.length} sent ${sent} median ${Math.round(median(ms))} ms (vit ${Math.round(median(vm))})`);
    }
  }
  res.runs = out;
  return res;
}
