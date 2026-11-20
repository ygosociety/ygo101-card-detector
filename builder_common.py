# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Helpers shared by the offline builders (build_dataset.py, build_index.py):
the card list fetch, the CDN image download and the label slug.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request
from pathlib import Path
from typing import TypedDict

# Public card API and CDN (build time only). Overridable for local builds.
API_URL = os.getenv("YGO_CARDS_URL", "https://api.ygo101.com/cards/search")
CDN_BASE = os.getenv("YGO_CDN_BASE", "https://cdn.ygo101.com/images/cards")
FETCH_TIMEOUT = 300
# The API and CDN sit behind a bot filter that answers urllib's default
# "Python-urllib/x.y" agent with 403, so the builders name themselves.
USER_AGENT = "ygo101-card-detector/0.1 (builder)"

log = logging.getLogger("ygo-builder")

class CardImage(TypedDict):
    id: int


class _CardRequired(TypedDict):
    id: int
    name: str


class Card(_CardRequired, total=False):
    """A card as returned by the ygo101 search API (only the fields the builders read)."""
    card_images: list[CardImage]
    type: str
    attribute: str
    race: str


def slug(name: str) -> str:
    """'Dark Magician' -> 'Dark-Magician'; any run of non-alphanumerics becomes one dash."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-")


def fetch_cards(url: str = API_URL) -> list[Card]:
    """Fetch the full card list. The API returns a single JSON array."""
    print("Fetching cards from API...")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as r:
        cards = json.load(r)
    if not isinstance(cards, list):
        raise ValueError(f"unexpected card list payload from {url}: {type(cards).__name__}")
    print(f"  {len(cards)} cards")
    return cards


def download_one(image_id: int, dest: Path) -> bool:
    """Download one card image to dest. A non-empty cached file counts as success."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    url = f"{CDN_BASE}/{image_id}.jpg"
    try:
        urllib.request.urlretrieve(url, str(dest))
        return True
    except Exception as e:
        log.warning("download failed: image %s from %s: %s", image_id, url, e)
        # A partial file would otherwise be taken as cached on the next run.
        dest.unlink(missing_ok=True)
        return False
