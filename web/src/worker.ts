// SPDX-License-Identifier: AGPL-3.0-or-later
// ygo101 card detector worker (module worker). Built on its own (web/build.mjs) and served
// with the model files from the versioned CDN folder; the page only talks to it with
// postMessage (protocol.ts). Model files are cached in Cache Storage per version and checked
// against the manifest's SHA-256 before use.
import { CardDetector } from "./detector.ts";
import { IMGSZ, IdMap, pyRound, type Rgb } from "./postprocess.ts";
import { PROTOCOL_VERSION, type Backend, type FromWorker, type Manifest, type ToWorker } from "./protocol.ts";

type Stage = Extract<FromWorker, { type: "error" }>["stage"];
const CACHE_PREFIX = "card-detector-";
let detector: CardDetector | null = null;

const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

async function sha256(buf: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Fetch every manifest file through Cache Storage `card-detector-<version>`, reporting progress. */
async function fetchAll(baseUrl: string, m: Manifest): Promise<Record<keyof Manifest["files"], ArrayBuffer>> {
  const cacheName = CACHE_PREFIX + m.version;
  for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== cacheName) await caches.delete(k);
  const cache = await caches.open(cacheName);
  const entries = Object.entries(m.files) as [keyof Manifest["files"], Manifest["files"]["yolo"]][];
  const total = entries.reduce((s, [, f]) => s + f.bytes, 0);
  let loaded = 0;
  const out = {} as Record<keyof Manifest["files"], ArrayBuffer>;
  for (const [key, f] of entries) {
    const url = new URL(f.path, baseUrl).href;
    let res = await cache.match(url);
    let buf: ArrayBuffer;
    if (res) {
      buf = await res.arrayBuffer();
      loaded += f.bytes;
    } else {
      res = await fetch(url, { mode: "cors", credentials: "omit" });
      if (!res.ok || !res.body) throw Object.assign(new Error(`${url}: HTTP ${res.status}`), { stage: "download" });
      const reader = res.body.getReader();
      const parts: Uint8Array[] = [];
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        loaded += value.length;
        post({ type: "progress", loaded, total });
      }
      const all = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
      let o = 0;
      for (const p of parts) all.set(p, (o += p.length) - p.length);
      buf = all.buffer;
    }
    if ((await sha256(buf)) !== f.sha256) {
      await cache.delete(url);
      throw Object.assign(new Error(`${f.path}: SHA-256 mismatch`), { stage: "hash" });
    }
    await cache.put(url, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } }));
    out[key] = buf;
  }
  post({ type: "progress", loaded: total, total });
  return out;
}

async function init(msg: Extract<ToWorker, { type: "init" }>) {
  if (msg.v !== PROTOCOL_VERSION) throw Object.assign(new Error(`protocol ${msg.v}`), { stage: "init" });
  const files = await fetchAll(msg.baseUrl, msg.manifest);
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
  detector = new CardDetector(ort, yolo, vit, labels, idMap);
  const t = performance.now();
  await detector.detect({ width: 64, height: 64, data: new Uint8Array(64 * 64 * 3) });
  post({ type: "ready", backend: msg.backend, warmupMs: performance.now() - t });
}

function toRgb(bitmap: ImageBitmap, w = bitmap.width, h = bitmap.height): Rgb {
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("no 2d context");
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(bitmap, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const rgb = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return { width: w, height: h, data: rgb };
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
