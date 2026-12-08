// SPDX-License-Identifier: AGPL-3.0-or-later
// ygo101 card detector worker (module worker). Built on its own (web/build.mjs) and served
// with the model files from the versioned CDN folder; the page only talks to it with
// postMessage (protocol.ts). Model files are cached in Cache Storage per version and checked
// against the manifest's SHA-256 before use.
import { CardDetector } from "./detector.ts";
import { toRgb } from "./image.ts";
import { IMGSZ, IdMap, pyRound } from "./postprocess.ts";
import { fetchAll, forgetVerified } from "./files.ts";
import { PROTOCOL_VERSION, type Backend, type FromWorker, type ToWorker } from "./protocol.ts";
import { timedWarmup, warmVit } from "./warmup.ts";

type Stage = Extract<FromWorker, { type: "error" }>["stage"];
let detector: CardDetector | null = null;

type Files = Record<"yolo" | "vit" | "labels" | "idMap", ArrayBuffer>;
const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

async function init(msg: Extract<ToWorker, { type: "init" }>) {
  if (msg.v !== PROTOCOL_VERSION) throw Object.assign(new Error(`protocol ${msg.v}`), { stage: "init" });
  const files = (await fetchAll(msg.baseUrl, msg.manifest, post, ["yolo", "vit", "labels", "idMap"])) as Files;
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
  // ORT is loaded at runtime from the same versioned folder, so the page never bundles it.
  const ort = (await import(/* @vite-ignore */ `${msg.ortWasmBase}ort.webgpu.bundle.min.mjs`)) as typeof import("onnxruntime-web");
  ort.env.wasm.wasmPaths = msg.ortWasmBase;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const providers: Backend[] = msg.backend === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];
  let yolo, vit;
  try {
    const opts = { executionProviders: providers, graphOptimizationLevel: "all" as const };
    yolo = await ort.InferenceSession.create(new Uint8Array(files.yolo), opts);
    vit = await ort.InferenceSession.create(new Uint8Array(files.vit), opts);
  } catch (e) {
    throw Object.assign(e instanceof Error ? e : new Error(String(e)), { stage: "session" });
  }
  const labels = JSON.parse(new TextDecoder().decode(files.labels)) as string[];
  const idMap = new IdMap(JSON.parse(new TextDecoder().decode(files.idMap)));
  const d = (detector = new CardDetector(ort, yolo, vit, labels, idMap));
  // The first run compiles the WebGPU shaders (seconds); only the second, warm run is timed. The blank
  // image has no cards, so one ViT crop is warmed on its own (else the first real scan pays its compile).
  const blank = { width: 64, height: 64, data: new Uint8Array(64 * 64 * 3) };
  const warmupMs = await timedWarmup(() => d.detect(blank), [() => warmVit(ort, vit)]);
  post({ type: "ready", backend: msg.backend, warmupMs });
}

self.onmessage = async (ev: MessageEvent<ToWorker>) => {
  const msg = ev.data;
  try {
    if (msg.type === "init") await init(msg);
    else if (msg.type === "detect") {
      if (!detector) throw Object.assign(new Error("not initialised"), { stage: "detect" });
      const t = performance.now();
      const img = toRgb(msg.image);
      const r = Math.min(IMGSZ / img.height, IMGSZ / img.width);
      const resized = toRgb(msg.image, pyRound(img.width * r), pyRound(img.height * r));
      msg.image.close();
      const cards = await detector.detect(img, resized);
      post({ type: "result", id: msg.id, cards, ms: performance.now() - t });
    } else if (msg.type === "dispose") {
      detector = null;
      self.close();
    }
  } catch (e) {
    const err = e as Error & { stage?: Stage };
    post({
      type: "error",
      id: msg.type === "detect" ? msg.id : undefined,
      stage: err.stage ?? (msg.type === "init" ? "init" : "detect"),
      message: String(err.message ?? e),
    });
  }
};
