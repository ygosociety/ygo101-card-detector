# ygo101 card detector

The card scanner behind "scan cards" on [ygo101.com](https://ygo101.com): it finds Yu-Gi-Oh!
cards in a photo or screenshot and names them. ygo101.com runs this source, unmodified, at the
commit of each release of this repository.

- **Licence:** AGPL-3.0-or-later (`LICENSE`); third-party notices in `NOTICE`.
- Card detection and classification: [HichTala/draw2](https://github.com/HichTala/draw2)
  (code and models, AGPL-3.0) on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
  (AGPL-3.0); the optional nearest-neighbour index embeds with
  [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k) (Apache-2.0).
- Card names and ids: [YGOPRODeck](https://ygoprodeck.com).

---

Yu-Gi-Oh! card detection and identification. Two ways to integrate:

- **Python module** — import `detector` directly in your code
- **REST API** — FastAPI service for image uploads and async YouTube jobs

Pipeline: YOLO v11 OBB detection → art hash lookup (optional, see [Art index](#art-index-optional-much-faster)) → perspective warp → ViT classification of the cards the lookup did not name.

## Installation

```bash
cd ygo-card-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Python Module

```python
from detector import detect, detect_youtube

# Image (file path, numpy BGR array, or PIL Image)
result = detect("screenshot.png")
for card in result["cards"]:
    print(card["name"], card["conf"])
# result["image"] — annotated RGB numpy array

# YouTube video
def on_progress(progress, cards):
    print(f"{progress*100:.0f}% — {len(cards)} cards found", end="\r")

cards = detect_youtube(
    "https://www.youtube.com/watch?v=...",
    frame_step=15,          # check every Nth frame (default: YGO_FRAME_STEP or 30)
    on_progress=on_progress,
)
for card in cards:
    print(card["name"], card["conf"])
```

See `example.py` for a runnable script.

## REST API

Requires Redis for YouTube job tracking.

> **Internal service.** In production only `ygo101-api` reaches it: the API proxies `/card-detector/*` to any signed-in user (and `/admin/card-detector/stats` to admins only); the detector publishes no port and sends no CORS headers. When `DETECTOR_INTERNAL_SECRET` is set, every request except `GET /health` must carry it in `X-Internal-Secret` (the API proxy adds it); otherwise it gets `401` before its body is read. A declared body over 51 MB gets `413` before it is read; a streamed (chunked) body is cut off with `413` as soon as it passes 51 MB.

```bash
source .venv/bin/activate
python api.py
# → http://localhost:8000
# → http://localhost:8000/docs  (Swagger UI)
```

Or via Makefile from the ygo root:

```bash
make start_card_detector
```

### `POST /detect`

```bash
curl -X POST "http://localhost:8000/detect?min_conf=15" -F "file=@screenshot.png" \
  -H "X-Internal-Secret: $DETECTOR_INTERNAL_SECRET"   # only when the secret is set
```

`min_conf` (optional, 0-100, default `YGO_MIN_RESOLVE_CONF`) is the floor for `resolved`; `/detect/async` takes it as a query parameter and `/detect/youtube` in the JSON body.

`/detect/async` grid-slices Neuron deck exports; pass `?neuron=false` to run plain `detect()` like sync `/detect` (photos, where a dark top could be misread as an export). Prefer it for multi-card images: on the prod CPU a 55-card image takes about 40 s, close to the proxy's 60 s timeout.

Images can be up to 50 MB and 50 megapixels (`413` above that).

Each card has:

| Field | Meaning |
|-------|---------|
| `card_id` | Catalogue card id. Alternate arts are mapped back to their card (needs the id map, see below). |
| `image_id` | The card art the classifier matched (label suffix). Equals `card_id` for a primary art. |
| `conf` | Confidence, **0-100**. For a card named by its art hash: the share of equal hash bits (75-100). |
| `resolved` | `true` when `card_id` is a catalogue card and `conf >= min_conf`: safe to treat as that card (e.g. add it to a collection). Clients should use this instead of their own threshold. |
| `top_k` | Candidates `{name, conf}`, best first. Only the card itself when its art hash named it: no other card's art came close. |
| `corners` | The card's 4 corners `[x, y]` in the **uploaded image's** pixels (images only; `null` for videos). For a Neuron export it is the card's cell in the grid: the band crop and upscale are only preprocessing. What the positions mean (Main / Extra / Side, rows) is the client's call. |

```json
{
  "classifier": "ygo101-index",
  "cards": [
    {
      "name": "Dark Magician",
      "card_id": 46986414,
      "image_id": 36996508,
      "conf": 87.3,
      "resolved": true,
      "corners": [[12.0, 40.5], [110.2, 40.5], [110.2, 183.0], [12.0, 183.0]],
      "top_k": [
        { "name": "Dark Magician", "conf": 87.3 },
        { "name": "Dark Magician Girl", "conf": 4.1 }
      ]
    }
  ]
}
```

### `POST /detect/youtube`

Returns a `job_id` immediately (HTTP 202). `frame_step` is optional.

```bash
curl -X POST http://localhost:8000/detect/youtube \
  -H "Content-Type: application/json" \
  -d '{"url": "https://www.youtube.com/watch?v=...", "frame_step": 15}'
# → { "job_id": "abc-123" }
```

### `GET /jobs/{job_id}`

Poll for progress. Cards are returned incrementally.

```bash
curl http://localhost:8000/jobs/abc-123
```

```json
{
  "job_id": "abc-123",
  "status": "processing",
  "progress": 0.42,
  "cards": [{ "name": "Dark Magician", "conf": 87.3, "top_k": [...] }],
  "error": null
}
```

`status`: `pending` → `processing` → `done` / `failed`. Jobs expire after 2 hours.

### `GET /health`

```json
{ "status": "ok", "classifier": "ygo101-index", "models_loaded": true, "id_map_entries": 13950, "art_index_entries": 14464 }
```

`art_index_entries` is 0 when no [art index](#art-index-optional-much-faster) is in use.

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `REDIS_URL` | `redis://localhost:6379` | Redis connection (API only) |
| `YGO_FRAME_STEP` | `30` | Default frame sampling for video |
| `DETECTOR_INTERNAL_SECRET` | unset | Shared secret the API proxy sends in `X-Internal-Secret`. Unset = no check (transition only). |
| `DETECTOR_INTERNAL_SECRET_PREVIOUS` | unset | Also accepted, for a rotation without downtime. |
| `YGO_MIN_RESOLVE_CONF` | `15.0` | Default `min_conf` (0-100) for `resolved`. |
| `YGO_ROTATION_RETRY_CONF` | `15.0` | `detect()` classifies every box upright; a box whose top-1 conf (0-100) is below this is also tried at 90/180/270 and the most confident orientation wins. |
| `YGO_CROP_RETRY_CONF` | `15.0` | After the rotation retry, a box still under this (its small-box share for a 55-90 px box) is cropped once more with its box shrunk by `YGO_CROP_RETRY_SHRINK` (`0.12`); the new crop wins when it is more confident and reaches `YGO_CROP_RETRY_ACCEPT` (`15.0`, for every box size). |
| `YGO_CROP_RETRY_MAX` | `8` | At most this many boxes per image get the crop retry, the most confident first (one extra classification each). `0` turns it off. |
| `YGO_FAST_SCAN` | `true` | Look cards up by their art hash before the classifier. `false`, or no index files = every card goes to the classifier. |
| `YGO_ART_INDEX` | `index/idx` | Path of the art index without extension (`.bin` and `.json`). |
| `YGO_ART_MAX_DIST` / `YGO_ART_MIN_MARGIN` | `64` / `16` | An art hash names a card only within this many of 256 bits, and this many bits nearer than any other card. |
| `YGO_ID_MAP` | `index/id_map.json` | Image id -> card id map. Missing = `card_id` falls back to the image id. |
| `YGO_CARDS_URL` / `YGO_CDN_BASE` | public ygo101 API / CDN | Build-time sources for the builders. |

## Card id map

Classifier labels end in an **image** id. `python build_id_map.py` fetches the card list once and writes
`index/id_map.json` (`build_index.py` writes it too); the Docker build runs it. Without it, `card_id`
is the image id, which is wrong for alternate arts, and `/health` shows `id_map_entries: 0`.

## Art index (optional, much faster)

Classifying a card costs a ViT pass; comparing a 256-bit hash of its art with the hashes of all known
arts takes a few milliseconds. With an art index, `detect()` and the Neuron slices (so images, exports
and video frames) name every card whose art is a sure match that way, and classify only the rest:
blurred or tiny cards, arts two cards share, and cards that are not in the index yet. A new
card therefore gets the classifier's answer, as without the index, unless it shows the art of a known
card.

The index is the pair of files the browser detector uses, about 1.1 MB for 14,500 arts: `idx.bin`
(hashes) and `idx.json` (ids and names). It holds no images. Copy both to `index/` together with the
release's `manifest.json` (its checksums prove that the two belong together), or build it from a
folder of card images named `<image_id>.jpg`. The Docker build copies them from the release in the
build argument `YGO_ART_INDEX_URL` (empty: leave them out) with
`python fetch_art_index.py <release url>`.

```bash
python web/tools/arthash.py index <cards_dir> <cards.json> <labels.json> index/idx
python web/tools/arthash.py names index/idx <labels.json> index/id_map.json
```

`/health` shows `art_index_entries`, the log says `[art-hash] N arts loaded` at start, and per image how many cards were named by their art.

## Custom card index (optional)

Build a nearest-neighbor index from ygo101 card images (~30-60 min first run):

```bash
python build_index.py
```

The API and module auto-detect the index on startup and switch classifier automatically.

## Files

| File | What it does |
|------|-------------|
| `detector.py` | Core module — `detect()`, `detect_youtube()` |
| `video.py` | YouTube download (shared yt-dlp options) and video frame sampling |
| `api.py` | FastAPI service |
| `app.py` | Demo app (Streamlit) — image, video, and YouTube UI |
| `example.py` | Runnable usage examples |
| `build_index.py` | Builds ygo101 nearest-neighbor index |
| `build_dataset.py` | Packages card images as a HuggingFace dataset |
| `build_id_map.py` | Builds the image id -> card id map |
| `art_hash.py` | Names cards by a hash of their art, before the classifier |
| `card_ids.py` | Loads the id map and resolves a label's image id to its card id |
| `builder_common.py` | Card list fetch, CDN image download and label slug shared by the builders |
| `bench/` | Regression bench: `python bench/bench.py --scales 1,0.75,0.5,0.35` runs `detect()` on 16 ygo101 deck exports with known decklists, at full size and downscaled (top-1, recall, precision, per-card precision/recall, timing; `--no-crop-retry` for the numbers without the crop retry; last numbers in `bench/results.json`). `make_exports.mjs` renders the images. |

## Demo

A Streamlit app (`app.py`) is included to try the detector without writing any code.

```bash
source .venv/bin/activate
streamlit run app.py
# → http://localhost:8501
```

Three tabs:
- **Image** — upload a screenshot and see annotated bounding boxes + top predictions
- **Video file** — upload a local clip, cards are identified frame by frame
- **YouTube** — paste a URL, the video is downloaded and processed live
