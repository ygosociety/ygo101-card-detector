# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Regression bench: detect() on real ygo101 deck exports with known decklists.

    python bench/bench.py [--out results.json] [--scales 1,0.5,0.35]

images/ and decks.json come from make_exports.mjs (the site's own "Export as
Image" renderer on public tournament decks). For each image it reports:

  boxes    YOLO boxes
  cards    boxes detect() classified
  top1     boxes whose top-1 is a card of the decklist / boxes (skipped boxes are misses)
  recall   decklist cards found with conf >= MIN_RESOLVE_CONF / decklist size
  ms       detect() wall time (after one warm-up call)

--scales also runs each image downscaled (cv2.INTER_AREA) and saved as JPEG
quality 70, like a phone screenshot of a deck: 0.5 halves the card height
(about 60 px tall cards on these exports), 0.35 is about 40 px. "card_px" is the
median box height.

A prediction counts as correct when its card_id or its name matches a decklist
card that is not already matched (multiset), so extra copies are not double counted.
Set YGO_ID_MAP to an id map (build_id_map.py) to map alternate arts to card ids;
without it the name match covers them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

import detector  # noqa: E402


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def score(cards: list[detector.Card], decklist: list[dict], min_conf: float) -> tuple[int, int]:
    """(correct top-1 among all classified cards, correct among cards with conf >= min_conf)."""
    by_id = {c["id"]: norm(c["name"] or "") for c in decklist}

    def matches(threshold: float) -> int:
        left = Counter(by_id[c["id"]] for c in decklist)
        hit = 0
        for card in cards:
            if card["conf"] < detector.resolve_floor(threshold, card.get("box_px")):
                continue
            key = by_id.get(card["card_id"]) or norm(card["name"])
            if left[key] > 0:
                left[key] -= 1
                hit += 1
        return hit

    return matches(float("-inf")), matches(min_conf)


def degraded(path: Path, scale: float) -> str:
    """The image at `scale` (1: the file itself), downscaled and re-saved as JPEG q70 in a temp file."""
    if scale == 1:
        return str(path)
    import cv2
    import tempfile

    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    out = Path(tempfile.gettempdir()) / f"bench-{path.stem}-{scale:g}.jpg"
    cv2.imwrite(str(out), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return str(out)


def run(decks: list[dict], scale: float) -> dict:
    rows = []
    for deck in decks:
        boxes: list[int] = []
        heights: list[float] = []
        real_predict = detector._loaded()["yolo"].predict

        def counting_predict(*a, **kw):
            out = real_predict(*a, **kw)
            obb = out[0].obb
            boxes.append(len(obb.xyxyxyxyn))
            if len(obb.xyxyxyxyn):
                heights.extend(float(v) for v in obb.xywhr[:, 2:4].max(dim=1).values.cpu())
            return out

        detector._loaded()["yolo"].predict = counting_predict
        try:
            t0 = time.perf_counter()
            cards = detector.detect(degraded(HERE / "images" / deck["file"], scale))["cards"]
            ms = (time.perf_counter() - t0) * 1000
        finally:
            del detector._loaded()["yolo"].predict
        correct, resolved = score(cards, deck["cards"], detector.MIN_RESOLVE_CONF)
        rows.append({"file": deck["file"], "decklist": len(deck["cards"]), "boxes": boxes[0],
                     "cards": len(cards), "correct": correct, "resolved_correct": resolved,
                     "card_px": round(sorted(heights)[len(heights) // 2]) if heights else 0,
                     "ms": round(ms)})

    total = {k: sum(r[k] for r in rows) for k in ("decklist", "boxes", "cards", "correct", "resolved_correct", "ms")}
    summary = {
        "top1": total["correct"] / max(1, total["boxes"]),
        "recall": total["resolved_correct"] / max(1, total["decklist"]),
        "ms_per_image": total["ms"] / len(rows),
        "ms_per_box": total["ms"] / max(1, total["boxes"]),
        **total,
    }
    print(f"scale {scale:g}")
    print(f"{'file':<20}{'list':>6}{'boxes':>7}{'cards':>7}{'px':>5}{'top1':>8}{'recall':>8}{'ms':>8}")
    for r in rows:
        print(f"{r['file']:<20}{r['decklist']:>6}{r['boxes']:>7}{r['cards']:>7}{r['card_px']:>5}"
              f"{r['correct'] / max(1, r['boxes']):>8.1%}{r['resolved_correct'] / r['decklist']:>8.1%}{r['ms']:>8}")
    print(f"{'all':<20}{total['decklist']:>6}{total['boxes']:>7}{total['cards']:>7}{'':>5}"
          f"{summary['top1']:>8.1%}{summary['recall']:>8.1%}{summary['ms_per_image']:>8.0f}"
          f"   ({summary['ms_per_box']:.1f} ms/box)")
    return {"scale": scale, "summary": summary, "images": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", help="write the results JSON here")
    parser.add_argument("--scales", default="1", help="comma-separated image scales (default 1)")
    args = parser.parse_args()

    decks = json.loads((HERE / "decks.json").read_text())
    detector.load()
    detector.detect(str(HERE / "images" / decks[0]["file"]))  # warm-up

    runs = [run(decks, float(s)) for s in args.scales.split(",")]
    if args.out:
        body = runs[0] if len(runs) == 1 else {"runs": runs}
        Path(args.out).write_text(json.dumps(body, indent=1) + "\n")


if __name__ == "__main__":
    main()
