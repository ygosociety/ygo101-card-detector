// SPDX-License-Identifier: AGPL-3.0-or-later
// ygo101 card detector, HYBRID worker (T324 variant C): YOLO boxes, the art-region hash names every
// card, the 8-bit ViT runs only on ambiguous cards (needsVit). Same postMessage protocol as worker.ts;
// the manifest must also list hashBin + hashMeta. Built on its own (card-detector-hybrid.worker.js).
import { loadIndex, type HashIndex } from "./arthash.ts";
import { fetchAll, forgetVerified } from "./files.ts";
import { detectHybrid, type Vit } from "./hybrid.ts";
import { toRgb } from "./image.ts";
import { IMGSZ, IdMap, pyRound } from "./postprocess.ts";
import { PROTOCOL_VERSION, type Backend, type DetectedCard, type FromWorker, type ToWorker } from "./protocol.ts";
import { timedWarmup, warmVit } from "./warmup.ts";

type Stage = Extract<FromWorker, { type: "error" }>["stage"];
type Ort = typeof import("onnxruntime-web");
let state: { ort: Ort; yolo: import("onnxruntime-web").InferenceSession; idx: HashIndex; vit: Vit } | null = null;

type Files = Record<"yolo" | "vit" | "labels" | "idMap" | "hashBin" | "hashMeta", ArrayBuffer>;
const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

async function init(msg: Extract<ToWorker, { type: "init" }>) {
  if (msg.v !== PROTOCOL_VERSION) throw Object.assign(new Error(`protocol ${msg.v}`), { stage: "init" });
  if (!msg.manifest.files.hashBin || !msg.manifest.files.hashMeta) throw Object.assign(new Error("manifest has no art-hash index"), { stage: "init" });
  const files = (await fetchAll(msg.baseUrl, msg.manifest, post)) as Files;
  // A file that passed its check but does not load (or parse) may be a cached body changed after its
  // "verified" marker was written: drop the markers so the next init hashes the files again.
  try {
    await start(msg, files);
  } catch (e) {
    await forgetVerified(msg.baseUrl, msg.manifest);
    throw e;
  }
}

async function start(msg: Extract<ToWorker, { type: "init" }>, files: Files) {
  const ort = (await import(/* @vite-ignore */ `${msg.ortWasmBase}ort.webgpu.bundle.min.mjs`)) as Ort;
  ort.env.wasm.wasmPaths = msg.ortWasmBase;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const providers: Backend[] = msg.backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  let yolo, session;
  try {
    const opts = { executionProviders: providers, graphOptimizationLevel: "all" as const };
    yolo = await ort.InferenceSession.create(new Uint8Array(files.yolo), opts);
    session = await ort.InferenceSession.create(new Uint8Array(files.vit), opts);
  } catch (e) {
    throw Object.assign(e instanceof Error ? e : new Error(String(e)), { stage: "session" });
  }
  const dec = (b: ArrayBuffer) => JSON.parse(new TextDecoder().decode(b));
  const idx = loadIndex(files.hashBin, dec(files.hashMeta));
  const vit: Vit = { session, labels: dec(files.labels), idMap: new IdMap(dec(files.idMap)), batch: 8 };
  state = { ort, yolo, idx, vit };
  // The first run compiles the WebGPU shaders (seconds); only the second, warm run is timed. The blank
  // image has no cards, so one ViT crop is warmed on its own (else the first real scan pays its compile).
  const blank = { width: 64, height: 64, data: new Uint8Array(64 * 64 * 3) };
  const warmupMs = await timedWarmup(() => detectHybrid(ort, yolo, idx, vit, blank), [() => warmVit(ort, session)]);
  post({ type: "ready", backend: msg.backend, warmupMs });
}

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") await init(msg);
    else if (msg.type === "detect") {
      if (!state) throw Object.assign(new Error("not initialised"), { stage: "detect" });
      const t = performance.now();
      const img = toRgb(msg.image);
      const r = Math.min(IMGSZ / img.height, IMGSZ / img.width);
      const resized = toRgb(msg.image, pyRound(img.width * r), pyRound(img.height * r));
      msg.image.close();
      const found = await detectHybrid(state.ort, state.yolo, state.idx, state.vit, img, undefined, undefined, undefined, resized);
      const cards: DetectedCard[] = found.map((c, i) => ({
        box: i + 1, name: c.name, card_id: c.card_id ?? null, image_id: c.image_id ?? null, conf: c.conf, box_px: c.box_px,
        corners: c.corners, resolved: c.resolved,
      }));
      post({ type: "result", id: msg.id, cards, ms: performance.now() - t });
    } else if (msg.type === "dispose") {
      state = null;
      self.close();
    }
  } catch (e) {
    const err = e as Error & { stage?: Stage };
    post({ type: "error", id: msg.type === "detect" ? msg.id : undefined, stage: err.stage ?? (msg.type === "init" ? "init" : "detect"), message: String(err.message ?? e) });
  }
};
