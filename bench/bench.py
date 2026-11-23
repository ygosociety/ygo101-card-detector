# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Regression bench: detect() on real ygo101 deck exports with known decklists.

    python bench/bench.py [--out results.json] [--scales 1,0.75,0.5,0.35] [--no-crop-retry]

images/ and decks.json come from make_exports.mjs (the site's own "Export as
Image" renderer on public tournament decks). For each image it reports:

  boxes    YOLO boxes
  cards    boxes detect() classified
  top1     boxes whose top-1 is a card of the decklist / boxes (skipped boxes are misses)
  recall   decklist cards found with conf >= MIN_RESOLVE_CONF / decklist size
  precision  correct / all cards with conf >= MIN_RESOLVE_CONF (what the scanner adds)
  per-card precision / recall  the same per distinct card, averaged over cards (macro),
           plus the cards most often missed or named wrongly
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


WORST_CARDS = 8


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def score(cards: list[detector.Card], decklist: list[dict], min_conf: float) -> tuple[int, int]:
    """(correct top-1 among all classified cards, correct among cards with conf >= min_conf)."""
    stats = card_stats(cards, decklist, float("-inf"))
    return stats["tp"], card_stats(cards, decklist, min_conf)["tp"]


def card_stats(cards: list[detector.Card], decklist: list[dict], min_conf: float) -> dict:
    """
    Per-card counts for the predictions with conf >= their floor (resolve_floor of min_conf).

    tp: predictions matching a decklist copy not matched yet (multiset); fp: the other
    kept predictions; fn: decklist copies left unmatched. per_card maps a card key (the
    decklist name, normalised; a wrong prediction keeps its own name) to [tp, fp, fn].
    """
    by_id = {c["id"]: norm(c["name"] or "") for c in decklist}
    left = Counter(by_id[c["id"]] for c in decklist)
    per_card: dict[str, list[int]] = {}
    tp = fp = 0
    for card in cards:
        if card["conf"] < detector.resolve_floor(min_conf, card.get("box_px")):
            continue
        key = by_id.get(card["card_id"]) or norm(card["name"])
        row = per_card.setdefault(key, [0, 0, 0])
        if left[key] > 0:
            left[key] -= 1
            row[0] += 1
            tp += 1
        else:
            row[1] += 1
            fp += 1
    for key, n in left.items():
        if n:
            per_card.setdefault(key, [0, 0, 0])[2] += n
    return {"tp": tp, "fp": fp, "fn": sum(left.values()), "per_card": per_card}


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
    per_card: dict[str, list[int]] = {}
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
        stats = card_stats(cards, deck["cards"], detector.MIN_RESOLVE_CONF)
        for key, (tp, fp, fn) in stats["per_card"].items():
            row = per_card.setdefault(key, [0, 0, 0])
            row[0] += tp
            row[1] += fp
            row[2] += fn
        rows.append({"file": deck["file"], "decklist": len(deck["cards"]), "boxes": boxes[0],
                     "cards": len(cards), "correct": correct, "resolved_correct": resolved,
                     "resolved_wrong": stats["fp"],
                     "card_px": round(sorted(heights)[len(heights) // 2]) if heights else 0,
                     "ms": round(ms)})

    total = {k: sum(r[k] for r in rows)
             for k in ("decklist", "boxes", "cards", "correct", "resolved_correct", "resolved_wrong", "ms")}
    # Per distinct card (macro): precision over cards the detector named at least once,
    # recall over cards of the decklists.
    named = [v for v in per_card.values() if v[0] + v[1]]
    listed = [v for v in per_card.values() if v[0] + v[2]]
    summary = {
        "top1": total["correct"] / max(1, total["boxes"]),
        "recall": total["resolved_correct"] / max(1, total["decklist"]),
        "precision": total["resolved_correct"] / max(1, total["resolved_correct"] + total["resolved_wrong"]),
        "card_precision": sum(v[0] / (v[0] + v[1]) for v in named) / max(1, len(named)),
        "card_recall": sum(v[0] / (v[0] + v[2]) for v in listed) / max(1, len(listed)),
        "distinct_cards": len(listed),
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
    print(f"precision {summary['precision']:.1%}  per-card precision {summary['card_precision']:.1%}"
          f"  per-card recall {summary['card_recall']:.1%}  ({summary['distinct_cards']} distinct cards)")
    worst = sorted(per_card.items(), key=lambda kv: (-(kv[1][1] + kv[1][2]), kv[0]))[:WORST_CARDS]
    worst = [(k, v) for k, v in worst if v[1] + v[2]]
    if worst:
        print("most missed / wrong (tp fp fn): " + ", ".join(f"{k} {v[0]} {v[1]} {v[2]}" for k, v in worst))
    return {"scale": scale, "summary": summary, "images": rows,
            "per_card": {k: {"tp": v[0], "fp": v[1], "fn": v[2]} for k, v in sorted(per_card.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", help="write the results JSON here")
    parser.add_argument("--scales", default="1", help="comma-separated image scales (default 1)")
    parser.add_argument("--no-crop-retry", action="store_true",
                        help="turn the low-confidence crop retry off (CROP_RETRY_MAX = 0), for before/after numbers")
    args = parser.parse_args()
    if args.no_crop_retry:
        detector.CROP_RETRY_MAX = 0

    decks = json.loads((HERE / "decks.json").read_text())
    detector.load()
    detector.detect(str(HERE / "images" / decks[0]["file"]))  # warm-up

    runs = [run(decks, float(s)) for s in args.scales.split(",")]
    if args.out:
        body = runs[0] if len(runs) == 1 else {"runs": runs}
        Path(args.out).write_text(json.dumps(body, indent=1) + "\n")


if __name__ == "__main__":
    main()
