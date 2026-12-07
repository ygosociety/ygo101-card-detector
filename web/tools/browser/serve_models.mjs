// SPDX-License-Identifier: AGPL-3.0-or-later
// Local static server for the on-device detector folder (dev and screenshots only; never prod):
// CORS for the cross-origin module worker, wasm/mjs types, optional throttle so the first-use
// download progress is visible. usage: node serve_models.mjs <dir> <port> [bytesPerSec]
import { createReadStream, statSync } from "node:fs";
import http from "node:http";
import { join, normalize } from "node:path";

const [dir, port, bps = "0"] = process.argv.slice(2);
const types = { ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
http.createServer((q, r) => {
  r.setHeader("access-control-allow-origin", "*");
  const name = normalize(decodeURIComponent(new URL(q.url, "http://x").pathname)).replace(/^\/+/, "");
  if (name.includes("..") || !/^[\w.-]+$/.test(name)) { r.statusCode = 404; return r.end(); }
  const p = join(dir, name);
  let st;
  try { st = statSync(p); } catch { r.statusCode = 404; return r.end(); }
  r.setHeader("content-type", types[name.slice(name.lastIndexOf("."))] || "application/octet-stream");
  r.setHeader("content-length", st.size);
  const s = createReadStream(p, { highWaterMark: 1 << 20 });
  const rate = Number(bps);
  if (!rate || st.size < 5e6) return s.pipe(r);
  s.on("data", (chunk) => { s.pause(); r.write(chunk); setTimeout(() => s.resume(), (chunk.length / rate) * 1000); });
  s.on("end", () => r.end());
}).listen(Number(port), "127.0.0.1", () => console.log(`serving ${dir} on http://127.0.0.1:${port}/`));
