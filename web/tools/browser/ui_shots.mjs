// SPDX-License-Identifier: AGPL-3.0-or-later
// T324 screenshots of the deck import "Image (screenshot)" source with the on-device detector:
// consent dialog, download progress, result rows, at 390/1280 x light/dark. Local dev server +
// local model folder only. usage: node ui_shots.mjs <playwright-core dir> <headless_shell> <page url> <image> <out_dir>
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const [pwDir, exe, url, image, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const { chromium } = await import(pwDir + "/index.mjs");
const browser = await chromium.launch({ executablePath: exe, headless: true, args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--use-angle=metal"] });
const claims = { name: "Shots", sub: "shots", userId: "shots", role: "player", exp: Math.floor(Date.now() / 1000) + 86400, iat: Math.floor(Date.now() / 1000) };
const only = process.env.SHOTS_ONLY; // e.g. "1280-light" for a debug pass
// SHOTS_DATA = a local card-data folder (cards.json + images/): the card API and image CDN are answered
// from it, every other non-local request is blocked, so the shots use no network beyond 127.0.0.1.
const data = process.env.SHOTS_DATA;
const cards = data ? new Map(Object.values(JSON.parse(readFileSync(join(data, "cards.json"), "utf8"))).flat().map((c) => [c.id, c])) : new Map();
async function offline(route) {
  const u = new URL(route.request().url());
  if (u.hostname === "127.0.0.1" && u.port !== "5001") return route.continue();
  const origin = route.request().headers()["origin"] || "*";
  const cors = { "access-control-allow-origin": origin, "access-control-allow-credentials": "true", "access-control-allow-headers": "*, authorization, content-type", "access-control-allow-methods": "GET, POST, OPTIONS" };
  if (route.request().method() === "OPTIONS") return route.fulfill({ status: 204, headers: cors });
  if (u.pathname === "/cards" && u.searchParams.get("ids")) {
    const list = u.searchParams.get("ids").split(",").map(Number).flatMap((id) => (cards.has(id) ? [cards.get(id)] : []));
    return route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(list), headers: cors });
  }
  if (u.pathname.startsWith("/cards/search")) return route.fulfill({ status: 200, contentType: "application/json", body: "[]", headers: cors });
  const img = data && /^\/images\/[\w/.-]+$/.test(u.pathname) && !u.pathname.includes("..") ? join(data, u.pathname) : null;
  if (img && existsSync(img)) return route.fulfill({ status: 200, body: readFileSync(img), contentType: img.endsWith(".png") ? "image/png" : "image/jpeg" });
  return route.abort();
}
for (const width of [390, 1280]) {
  for (const theme of ["light", "dark"]) {
    if (only && only !== `${width}-${theme}`) continue;
    const ctx = await browser.newContext({ viewport: { width, height: width === 390 ? 844 : 900 }, colorScheme: theme, deviceScaleFactor: 1 });
    await ctx.addInitScript(([c, t]) => {
      localStorage.setItem("dev_fake_session", JSON.stringify(c));
      localStorage.setItem("theme", t);
      // debug: log the worker's "ready"/"error" messages (warm-up time) to the page console
      const W = window.Worker;
      window.Worker = class extends W {
        constructor(...a) {
          super(...a);
          this.addEventListener("message", (e) => {
            const m = e.data;
            if (m && m.type !== "progress") console.log("[detector worker]", JSON.stringify(m).slice(0, 200));
          });
        }
        postMessage(m, t) {
          console.log("[detector worker] <-", m && m.type);
          return super.postMessage(m, t);
        }
      };
    }, [claims, theme]);
    await ctx.route(/^(?!http:\/\/127\.0\.0\.1:(?!5001))/, offline);
    const page = await ctx.newPage();
    page.on("pageerror", (e) => console.log("[pageerror]", String(e).slice(0, 200)));
    page.on("console", (m) => { if (/detector|device|worker|ort|webgpu/i.test(m.text())) console.log("[console]", m.text().slice(0, 300)); });
    page.on("worker", (w) => { console.log("[worker]", w.url().slice(0, 80)); w.on("console", (m) => console.log("[worker console]", m.text().slice(0, 300))); });
    const tag = `${width}-${theme}`;
    await page.goto(url, { waitUntil: "networkidle", timeout: 120000 });
    await page.setInputFiles('input[aria-label="Choose a deck image"]', image);
    await page.getByRole("button", { name: "Read cards" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.waitFor({ timeout: 60000 });
    await page.waitForTimeout(400);
    await page.screenshot({ path: join(out, `consent-${tag}.png`) });
    await dialog.getByRole("button", { name: /^Download/ }).click();
    const bar = page.getByRole("progressbar", { name: "Downloading the card scanner" });
    await bar.waitFor({ timeout: 60000 });
    await page.waitForTimeout(1500);
    await bar.scrollIntoViewIfNeeded();
    await page.screenshot({ path: join(out, `progress-${tag}.png`) });
    const t0 = Date.now();
    const storage = () => page.evaluate(() => JSON.stringify(Object.fromEntries(Object.entries(localStorage).filter(([k]) => k.includes("cardDetect")))));
    try {
      await page.locator('[data-testid="image-row"], [role="alert"]').first().waitFor({ timeout: Number(process.env.SHOTS_WAIT_MS || 300000) });
    } catch {
      console.log(tag, "NO ROWS, storage:", await storage());
      await page.screenshot({ path: join(out, `failed-${tag}.png`) });
      await ctx.close();
      continue;
    }
    const alert = await page.locator('[role="alert"]').allInnerTexts();
    if (alert.length) {
      console.log(tag, "FAILED, alert:", alert.join(" | "), "| storage:", await page.evaluate(() => JSON.stringify(Object.fromEntries(Object.entries(localStorage).filter(([k]) => k.includes("cardDetect"))))));
      await page.screenshot({ path: join(out, `failed-${tag}.png`) });
      await ctx.close();
      continue;
    }
    const rows = await page.getByTestId("image-row").count();
    const totals = await page.getByTestId("image-row-totals").innerText();
    await page.getByTestId("image-row-totals").scrollIntoViewIfNeeded();
    await page.screenshot({ path: join(out, `result-${tag}.png`) });
    console.log(tag, "rows", rows, "|", totals.replace(/\s+/g, " "), "| after download", Date.now() - t0, "ms");
    await ctx.close();
  }
}
await browser.close();
