#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Build the image id -> card id map the detector uses to return catalogue card ids
(classifier labels carry image ids; alternate arts have image ids that are not
card ids).

Fetches the card list from the public card API once (build time only).

Usage:
  python build_id_map.py                       # writes index/id_map.json
  python build_id_map.py --out /app/id_map.json
  YGO_CARDS_URL=http://localhost:5000/cards/search python build_id_map.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import card_ids
from builder_common import fetch_cards


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the detector's image id -> card id map")
    parser.add_argument("--out", default=str(card_ids.DEFAULT_ID_MAP), help="Output JSON path")
    args = parser.parse_args()

    image_to_card = card_ids.build(fetch_cards())
    if not image_to_card:
        raise SystemExit("card list produced an empty id map")
    out = Path(args.out)
    card_ids.save(image_to_card, out)
    alt = sum(1 for k, v in image_to_card.items() if k != v)
    print(f"id map -> {out}  ({len(image_to_card)} image ids, {alt} alternate arts)")


if __name__ == "__main__":
    main()
