// SPDX-License-Identifier: AGPL-3.0-or-later
// Model download for the workers: every manifest file goes through Cache Storage
// `card-detector-<version>` (older versions deleted) and reports progress.
//
// Write and hash rules (item 57):
// - A file is written to the cache only after a real download (a cached read writes nothing).
// - SHA-256 runs on every download. A cached file is hashed only when its "verified" marker is
//   missing or does not match; the marker is a tiny entry in the same cache, keyed by the file's
//   URL + `?verified=<manifest sha256>` and holding { sha256, bytes }, written after the file.
// - A cached file is re-downloaded when its size is not the manifest's, or when it is hashed
//   (no marker) and the hash is wrong.
// - Not seen without a hash: a same-size body changed after its marker was written. The workers
//   call forgetVerified() when init fails after the files were read (a model that does not load,
//   JSON that does not parse), so the next init hashes again and re-downloads a bad file.
import type { FromWorker, Manifest, ManifestFile } from "./protocol.ts";

export const CACHE_PREFIX = "card-detector-";
export type FileKey = keyof Manifest["files"];

async function sha256(buf: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Cache key of a file's "verified" marker (a different URL, so cache.match(url) never sees it). */
export const markerUrl = (url: string, f: ManifestFile) => `${url}?verified=${f.sha256}`;

async function hasMarker(cache: Cache, url: string, f: ManifestFile): Promise<boolean> {
  const res = await cache.match(markerUrl(url, f));
  if (!res) return false;
  try {
    const m = (await res.json()) as { sha256?: string; bytes?: number };
    return m.sha256 === f.sha256 && m.bytes === f.bytes;
  } catch {
    return false;
  }
}

const putMarker = (cache: Cache, url: string, f: ManifestFile) =>
  cache.put(markerUrl(url, f), new Response(JSON.stringify({ sha256: f.sha256, bytes: f.bytes }), { headers: { "content-type": "application/json" } }));

async function download(url: string, onBytes: (n: number) => void): Promise<ArrayBuffer> {
  const res = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!res.ok || !res.body) throw Object.assign(new Error(`${url}: HTTP ${res.status}`), { stage: "download" });
  const reader = res.body.getReader();
  const parts: Uint8Array[] = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onBytes(value.length);
  }
  const all = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) all.set(p, (o += p.length) - p.length);
  return all.buffer;
}

export async function fetchAll(baseUrl: string, m: Manifest, post: (msg: FromWorker) => void, only?: FileKey[]): Promise<Partial<Record<FileKey, ArrayBuffer>>> {
  const cacheName = CACHE_PREFIX + m.version;
  for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== cacheName) await caches.delete(k);
  const cache = await caches.open(cacheName);
  const entries = (Object.entries(m.files) as [FileKey, NonNullable<Manifest["files"][FileKey]>][]).filter(([k, f]) => f && (!only || only.includes(k)));
  const total = entries.reduce((s, [, f]) => s + f.bytes, 0);
  let loaded = 0;
  const out: Partial<Record<FileKey, ArrayBuffer>> = {};
  for (const [key, f] of entries) {
    const url = new URL(f.path, baseUrl).href;
    const res = await cache.match(url);
    let buf: ArrayBuffer | null = res ? await res.arrayBuffer() : null;
    if (buf) {
      const sizeOk = buf.byteLength === f.bytes;
      const marked = sizeOk && (await hasMarker(cache, url, f));
      if (marked || (sizeOk && (await sha256(buf)) === f.sha256)) {
        if (!marked) await putMarker(cache, url, f); // hashed just now (e.g. cached before item 57)
        loaded += f.bytes;
      } else {
        // a changed or corrupted entry: drop it (and its marker) and download it again
        await cache.delete(url);
        await cache.delete(markerUrl(url, f));
        buf = null;
      }
    }
    if (!buf) {
      const before = loaded;
      buf = await download(url, (n) => {
        loaded += n;
        post({ type: "progress", loaded, total });
      });
      loaded = before + f.bytes;
      if ((await sha256(buf)) !== f.sha256) throw Object.assign(new Error(`${f.path}: SHA-256 mismatch`), { stage: "hash" });
      await cache.put(url, new Response(buf.slice(0), { headers: { "content-type": "application/octet-stream" } }));
      await putMarker(cache, url, f); // after the file: a crash in between only costs one more hash
    }
    out[key] = buf;
  }
  post({ type: "progress", loaded: total, total });
  return out;
}

/** Drop every file's "verified" marker, so the next fetchAll hashes the cached files again. */
export async function forgetVerified(baseUrl: string, m: Manifest): Promise<void> {
  try {
    const cache = await caches.open(CACHE_PREFIX + m.version);
    for (const f of Object.values(m.files)) if (f) await cache.delete(markerUrl(new URL(f.path, baseUrl).href, f));
  } catch {
    /* best effort: the error being reported is the init failure */
  }
}
