// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 (C) WebGPU: bundle bench75_page.ts, serve it + onnxruntime-web + the model files on 127.0.0.1,
// run it in the LOCAL Playwright chromium headless shell (no download), sample the browser's process
// tree RSS. usage: node run_bench75.mjs <esbuild bin> <playwright-core dir> <headless_shell> <ort dist dir> <opts.json> <out.json>
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync, mkdtempSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [esbuild, pwDir, exe, ortDir, optsPath, outPath] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const opts = JSON.parse(readFileSync(optsPath, "utf8"));
opts.ep = "webgpu";
const allowed = new Set([opts.yolo, opts.vit, opts.labels, opts.idMap, opts.hashBin, opts.hashMeta, opts.rgbIndex, ...opts.files.map((f) => `${opts.rgbDir}/${f}.rgb`), ...opts.files.map((f) => `${opts.rgbDir}/${f}.lb.rgb`)]);
const outDir = mkdtempSync(join(process.env.TMPDIR || tmpdir(), "t324-bench-"));
execFileSync(esbuild, [join(here, "bench75_page.ts"), "--bundle", "--format=esm", "--target=es2022", "--external:/ort/*", `--outfile=${outDir}/bench.js`], { stdio: "inherit" });
const html = '<!doctype html><meta charset="utf-8"><title>t324 bench</title><script type="module" src="/bench.js"></script>';
const types = { ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json" };
const srv = http.createServer((q, r) => {
  const u = new URL(q.url, "http://x");
  const send = (body, type = "application/octet-stream") => { r.setHeader("content-type", type); r.end(body); };
  try {
    if (u.pathname === "/") return send(html, "text/html");
    if (u.pathname === "/bench.js") return send(readFileSync(`${outDir}/bench.js`), "text/javascript");
    if (u.pathname === "/opts.json") return send(JSON.stringify(opts), "application/json");
    if (u.pathname.startsWith("/ort/")) {
      const name = u.pathname.slice(5);
      if (!/^[\w.-]+$/.test(name)) throw new Error("bad name");
      return send(readFileSync(join(ortDir, name)), types[name.slice(name.lastIndexOf("."))] || "application/octet-stream");
    }
    if (u.pathname.startsWith("/f/")) {
      const p = decodeURIComponent(u.pathname.slice(3));
      if (!allowed.has(p)) throw new Error("not allowed");
      return send(readFileSync(p));
    }
  } catch (e) { r.statusCode = 404; return r.end(String(e)); }
  r.statusCode = 404; r.end();
}).listen(0, "127.0.0.1");
await new Promise((ok) => srv.once("listening", ok));
const url = `http://127.0.0.1:${srv.address().port}/`;
const { chromium } = await import(pwDir + "/index.mjs");
const browser = await chromium.launch({ executablePath: exe, headless: true, args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--use-angle=metal"] }) // without these the headless shell hands out SwiftShader (CPU);
const page = await browser.newPage();
page.on("console", (m) => console.log("[page]", m.text()));
page.on("pageerror", (e) => console.log("[pageerror]", String(e)));
// browser process tree RSS (all descendants of this node process = the headless shell and its helpers)
const rootPid = process.pid; // chromium runs as our child; our own RSS is subtracted below
let peakMb = 0;
const sample = () => {
  if (!rootPid) return;
  const ps = execFileSync("ps", ["-A", "-o", "pid=,ppid=,rss="], { encoding: "utf8" }).trim().split("\n").map((l) => l.trim().split(/\s+/).map(Number));
  const tree = new Set([rootPid]);
  let grew = true;
  while (grew) { grew = false; for (const [pid, ppid] of ps) if (tree.has(ppid) && !tree.has(pid)) { tree.add(pid); grew = true; } }
  const mb = ps.filter(([pid]) => tree.has(pid) && pid !== rootPid).reduce((s, [, , rss]) => s + rss, 0) / 1024;
  peakMb = Math.max(peakMb, mb);
};
const timer = setInterval(sample, 250);
await page.goto(url);
const res = await page.waitForFunction(() => window.__done, null, { timeout: 30 * 60 * 1000, polling: 1000 }).then((h) => h.jsonValue());
clearInterval(timer);
sample();
writeFileSync(outPath, JSON.stringify({ runtime: `chromium-headless-shell ${browser.version()} onnxruntime-web webgpu`, browser_tree_peak_rss_mb: peakMb, ...res }, null, 1));
console.log("done; browser tree peak RSS MB", Math.round(peakMb), res.error ?? "");
await browser.close();
srv.close();
