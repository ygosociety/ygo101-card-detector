// SPDX-License-Identifier: AGPL-3.0-or-later
// Does WebGPU work in the local Playwright chromium headless shell? usage: node probe_webgpu.mjs <playwright-core dir> <headless_shell binary>
import http from "node:http";
const [pwDir, exe] = process.argv.slice(2);
const { chromium } = await import(pwDir + "/index.mjs");
const srv = http.createServer((q, r) => { r.setHeader("content-type", "text/html"); r.end("<!doctype html><title>p</title>"); }).listen(0, "127.0.0.1");
await new Promise((ok) => srv.once("listening", ok));
const url = `http://127.0.0.1:${srv.address().port}/`;
for (const args of [["--enable-unsafe-webgpu"], ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--use-angle=metal"], ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"]]) {
  const b = await chromium.launch({ executablePath: exe, headless: true, args });
  const p = await b.newPage();
  await p.goto(url);
  const r = await p.evaluate(async () => {
    if (!navigator.gpu) return { gpu: false };
    const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!a) return { gpu: true, adapter: null };
    const i = a.info || {};
    const d = await a.requestDevice();
    return { gpu: true, adapter: { vendor: i.vendor, arch: i.architecture, desc: i.description, fallback: i.isFallbackAdapter }, device: !!d, f16: a.features.has("shader-f16") };
  }).catch((e) => ({ err: String(e) }));
  console.log(JSON.stringify(args), b.version(), JSON.stringify(r));
  await b.close();
}
srv.close();
