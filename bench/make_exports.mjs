// Regenerates bench/images/*.jpg and bench/decks.json: real ygo101 "Export as
// Image" renders (ygo-core-images-utils YGODeckToImage, the code behind the
// deck page's export button) of public tournament decks, so every image has a
// known decklist. Read-only against prod: public deck + card APIs and the CDN.
//
//   NODE_PATH=../ygo-data/node_modules node bench/make_exports.mjs <cards.json> [decks-listing.json]
//
// cards.json is the public catalogue (curl https://api.ygo101.com/cards/search),
// used only for the card names stored as ground truth. Needs Playwright's
// Chromium and a built ../ygo-core-images-utils/dist.
import { createRequire } from "module";
import fs from "fs";
import http from "http";
import path from "path";
import { fileURLToPath } from "url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIST = path.resolve(HERE, "../../ygo-core-images-utils/dist");
const API = "https://api.ygo101.com/analyser/scraper/decks";
const CDN = "https://cdn.ygo101.com";
// Deck ids picked for variety: MD without side, 60-card main, TCG and Genesys with sides.
const DECK_IDS = ["297b6ed15986afe4", "68fd6b780f15a055", "a8998a71e41abda6", "73f64bbc550d2194"];

const names = new Map(JSON.parse(fs.readFileSync(process.argv[2], "utf8")).map((c) => [c.id, c.name]));
// Optional 2nd arg: a saved `${API}?limit=80` listing, to rebuild without the API.
const listing = process.argv[3] ? JSON.parse(fs.readFileSync(process.argv[3], "utf8")).decks : null;
const decks = [];
for (const id of DECK_IDS) {
  const deck = listing ? listing.find((d) => d.id === id) : (await (await fetch(`${API}/${id}`)).json()).deck;
  if (!deck) throw new Error(`bench deck ${id} not found`);
  decks.push(deck);
}

const server = http.createServer((req, res) => {
  const file = req.url === "/" ? null : path.join(DIST, path.basename(req.url));
  if (!file) {
    res.setHeader("content-type", "text/html");
    return res.end('<link rel="stylesheet" href="/style.css"><body></body>');
  }
  res.setHeader("content-type", file.endsWith(".js") ? "text/javascript" : "text/css");
  res.end(fs.readFileSync(file));
});
await new Promise((r) => server.listen(0, r));
const base = `http://localhost:${server.address().port}`;

const browser = await chromium.launch();
const page = await browser.newPage({ deviceScaleFactor: 1 });
await page.goto(base);
const out = [];
for (const deck of decks) {
  const b64 = await page.evaluate(async ({ deck, cdn }) => {
    const { YGODeckToImage } = await import("/deck.js");
    const ids = (xs) => xs.map((id) => ({ id }));
    const blob = await new YGODeckToImage({
      name: deck.name, mainDeck: ids(deck.mainDeck), extraDeck: ids(deck.extraDeck),
      sideDeck: ids(deck.sideDeck), cdnUrl: cdn,
    }).toImage();
    // JPEG (q 0.85) keeps the committed images small; the PNG is ~2 MB each.
    const bmp = await createImageBitmap(blob);
    const canvas = Object.assign(document.createElement("canvas"), { width: bmp.width, height: bmp.height });
    canvas.getContext("2d").drawImage(bmp, 0, 0);
    return canvas.toDataURL("image/jpeg", 0.85).split(",")[1];
  }, { deck, cdn: CDN });
  const file = `${deck.archetype.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.jpg`;
  fs.writeFileSync(path.join(HERE, "images", file), Buffer.from(b64, "base64"));
  const cards = [...deck.mainDeck, ...deck.extraDeck, ...deck.sideDeck];
  out.push({ file, deck_id: deck.id, archetype: deck.archetype,
             format: deck.format, cards: cards.map((id) => ({ id, name: names.get(id) ?? null })) });
  console.log(file, cards.length);
}
await browser.close();
server.close();
fs.writeFileSync(path.join(HERE, "decks.json"), JSON.stringify(out, null, 1) + "\n");
