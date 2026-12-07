// SPDX-License-Identifier: AGPL-3.0-or-later
// Model download for the workers: every manifest file goes through Cache Storage
// `card-detector-<version>` (older versions deleted), is SHA-256 checked, and reports progress.
import type { FromWorker, Manifest } from "./protocol.ts";

export const CACHE_PREFIX = "card-detector-";
export type FileKey = keyof Manifest["files"];

async function sha256(buf: ArrayBuffer): Promise<string> {
  const d = await crypto.subtle.digest("SHA-256", buf);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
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

