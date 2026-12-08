// SPDX-License-Identifier: AGPL-3.0-or-later
// fetchAll's cache rules (item 57): write only after a download, hash only on a download or when
// the "verified" marker is missing, re-download a changed entry. Synthetic bytes only.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { beforeEach, test } from "node:test";
import { CACHE_PREFIX, fetchAll, forgetVerified, markerUrl } from "../src/files.ts";
import type { Manifest } from "../src/protocol.ts";

const BASE = "https://cdn.example/models/card-detector/v9-test/";
const bytes = (n: number, seed: number) => Uint8Array.from({ length: n }, (_, i) => (i * 31 + seed) & 255);
const hex = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");
const BODIES: Record<string, Uint8Array> = { "a.onnx": bytes(3000, 1), "b.onnx": bytes(5000, 2), "labels.json": new TextEncoder().encode('["x"]'), "id_map.json": new TextEncoder().encode("{}") };
const manifest: Manifest = {
  version: "v9-test",
  source: "https://example/src",
  license: "AGPL-3.0-or-later",
  files: {
    yolo: { path: "a.onnx", bytes: 3000, sha256: hex(BODIES["a.onnx"]) },
    vit: { path: "b.onnx", bytes: 5000, sha256: hex(BODIES["b.onnx"]) },
    labels: { path: "labels.json", bytes: BODIES["labels.json"].length, sha256: hex(BODIES["labels.json"]) },
    idMap: { path: "id_map.json", bytes: BODIES["id_map.json"].length, sha256: hex(BODIES["id_map.json"]) },
  },
};
const url = (p: string) => new URL(p, BASE).href;

class FakeCache {
  store = new Map<string, Uint8Array>();
  puts: string[] = [];
  async match(k: string) {
    const b = this.store.get(k);
    return b ? new Response(b.slice()) : undefined;
  }
  async put(k: string, r: Response) {
    this.puts.push(k);
    this.store.set(k, new Uint8Array(await r.arrayBuffer()));
  }
  async delete(k: string) {
    return this.store.delete(k);
  }
}
let stores: Map<string, FakeCache>;
let fetches: string[];
let digests: number;
let served: Record<string, Uint8Array>;

const realDigest = crypto.subtle.digest.bind(crypto.subtle);
(crypto.subtle as { digest: typeof realDigest }).digest = ((alg: AlgorithmIdentifier, data: BufferSource) => {
  digests++;
  return realDigest(alg, data);
}) as typeof realDigest;
Object.assign(globalThis, {
  caches: {
    keys: async () => [...stores.keys()],
    delete: async (n: string) => stores.delete(n),
    open: async (n: string) => {
      if (!stores.has(n)) stores.set(n, new FakeCache());
      return stores.get(n)!;
    },
  },
  fetch: async (u: string) => {
    fetches.push(u);
    const b = served[new URL(u).pathname.split("/").pop()!];
    return b ? new Response(b.slice()) : new Response("nope", { status: 404 });
  },
});

const cache = () => stores.get(CACHE_PREFIX + manifest.version)!;
const load = (m: Manifest = manifest) => fetchAll(BASE, m, () => {});
const counters = () => {
  fetches = [];
  digests = 0;
  if (stores.has(CACHE_PREFIX + manifest.version)) cache().puts = [];
};

beforeEach(() => {
  stores = new Map();
  served = { ...BODIES };
  counters();
});

test("a fresh profile downloads, hashes and caches every file with its marker", async () => {
  stores.set(CACHE_PREFIX + "v8-old", new FakeCache());
  const out = await load();
  assert.deepEqual([...stores.keys()], [CACHE_PREFIX + "v9-test"], "older versions deleted, cache name = prefix + version");
  assert.equal(fetches.length, 4);
  assert.equal(digests, 4);
  assert.deepEqual(new Uint8Array(out.vit!), BODIES["b.onnx"]);
  const f = manifest.files.yolo;
  assert.ok(cache().puts.includes(url(f.path)) && cache().puts.includes(markerUrl(url(f.path), f)));
  assert.equal(cache().puts.length, 8, "file + marker per download");
});

test("the second load writes nothing, fetches nothing and hashes nothing", async () => {
  await load();
  counters();
  const out = await load();
  assert.equal(cache().puts.length, 0);
  assert.equal(fetches.length, 0);
  assert.equal(digests, 0, "the markers are respected");
  assert.deepEqual(new Uint8Array(out.yolo!), BODIES["a.onnx"]);
});

test("a file cached before markers existed is hashed once, gets its marker, and is not rewritten", async () => {
  await load();
  for (const f of Object.values(manifest.files)) await cache().delete(markerUrl(url(f!.path), f!));
  counters();
  await load();
  assert.equal(fetches.length, 0);
  assert.equal(digests, 4);
  assert.ok(cache().puts.every((k) => k.includes("?verified=")), "only markers written");
  counters();
  await load();
  assert.equal(digests + cache().puts.length + fetches.length, 0);
});

test("a corrupted cached body (same size, no marker) is hashed, dropped and downloaded again", async () => {
  await load();
  const f = manifest.files.vit;
  const bad = BODIES["b.onnx"].slice();
  bad[100] ^= 1;
  cache().store.set(url(f.path), bad);
  await cache().delete(markerUrl(url(f.path), f));
  counters();
  const out = await load();
  assert.deepEqual(fetches, [url(f.path)]);
  assert.deepEqual(new Uint8Array(out.vit!), BODIES["b.onnx"]);
  assert.deepEqual(cache().store.get(url(f.path)), BODIES["b.onnx"]);
});

test("a cached body of the wrong size is downloaded again even with a valid marker", async () => {
  await load();
  const f = manifest.files.yolo;
  cache().store.set(url(f.path), BODIES["a.onnx"].slice(0, 1000)); // truncated
  counters();
  const out = await load();
  assert.deepEqual(fetches, [url(f.path)]);
  assert.deepEqual(new Uint8Array(out.yolo!), BODIES["a.onnx"]);
});

test("a marker for another sha256 does not count: the entry is hashed and a changed file downloaded", async () => {
  await load();
  served["a.onnx"] = bytes(3000, 7);
  const m2: Manifest = { ...manifest, files: { ...manifest.files, yolo: { path: "a.onnx", bytes: 3000, sha256: hex(served["a.onnx"]) } } };
  counters();
  const out = await load(m2);
  assert.deepEqual(fetches, [url("a.onnx")]);
  assert.deepEqual(new Uint8Array(out.yolo!), served["a.onnx"]);
});

test("a download with the wrong hash fails with stage hash and caches nothing", async () => {
  served["b.onnx"] = bytes(5000, 9);
  await assert.rejects(load(), (e: Error & { stage?: string }) => e.stage === "hash");
  assert.equal(cache().store.has(url("b.onnx")), false);
  assert.equal(cache().store.has(markerUrl(url("b.onnx"), manifest.files.vit)), false);
});

test("forgetVerified (a failed init) makes the next load hash the cached files again", async () => {
  await load();
  await forgetVerified(BASE, manifest);
  counters();
  await load();
  assert.equal(fetches.length, 0);
  assert.equal(digests, 4);
});
