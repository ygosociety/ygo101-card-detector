# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Image id -> catalogue card id resolution.

Classifier labels end in an IMAGE id ("Dark-Magician-46986414"), one per card
art. Alternate arts have their own image id, which is not a card id in the
catalogue, so the detector maps it back to the card before returning it.

The map is a JSON object {"<image_id>": <card_id>} built offline from the card
catalogue (build_id_map.py, or build_index.py which writes it next to the
index). It is read from $YGO_ID_MAP, else index/id_map.json.

Without a map the detector keeps the legacy behaviour (card id = image id),
which is right for every card's primary art.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

log = logging.getLogger("ygo-detector")

ID_MAP_ENV = "YGO_ID_MAP"
DEFAULT_ID_MAP = Path(__file__).parent / "index" / "id_map.json"


class IdMap:
    """image id -> card id, with a fallback for image ids the map does not know."""

    def __init__(self, image_to_card: Mapping[int, int] | None = None) -> None:
        self._map: dict[int, int] = dict(image_to_card or {})
        self._card_ids: set[int] = set(self._map.values())

    def __len__(self) -> int:
        return len(self._map)

    def card_id(self, image_id: int | None) -> int | None:
        """
        The catalogue card id for a label's image id.

        - no map loaded: the image id itself (legacy; right for primary arts)
        - image id in the map: its card
        - image id unknown but itself a known card id: that card
        - otherwise: None (not a catalogue card, so the result is unresolved)
        """
        if image_id is None:
            return None
        if not self._map:
            return image_id
        if image_id in self._map:
            return self._map[image_id]
        return image_id if image_id in self._card_ids else None


def build(cards: Iterable[Mapping[str, object]]) -> dict[int, int]:
    """
    image id -> card id for every art of every catalogue card. A card with no
    card_images still maps its own id to itself.
    """
    out: dict[int, int] = {}
    for card in cards:
        card_id = card.get("id")
        if not isinstance(card_id, int):
            continue
        out.setdefault(card_id, card_id)
        images = card.get("card_images") or []
        if not isinstance(images, list):
            continue
        for img in images:
            image_id = img.get("id") if isinstance(img, Mapping) else None
            if isinstance(image_id, int):
                out[image_id] = card_id
    return out


def save(image_to_card: Mapping[int, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump({str(k): v for k, v in sorted(image_to_card.items())}, f)
    os.replace(tmp, path)


def map_path() -> Path:
    env = os.getenv(ID_MAP_ENV)
    return Path(env) if env else DEFAULT_ID_MAP


def load(path: Path | None = None) -> IdMap:
    """Read the id map; a missing or unreadable file gives an empty (legacy) map."""
    p = path or map_path()
    try:
        with open(p) as f:
            raw = json.load(f)
    except FileNotFoundError:
        log.warning("[id-map] %s not found: card_id falls back to the label's image id", p)
        return IdMap()
    except (OSError, ValueError) as e:
        log.warning("[id-map] could not read %s (%s): card_id falls back to the label's image id", p, e)
        return IdMap()
    if not isinstance(raw, dict):
        log.warning("[id-map] %s is not a JSON object: ignored", p)
        return IdMap()
    parsed: dict[int, int] = {}
    for k, v in raw.items():
        if str(k).isdigit() and isinstance(v, int):
            parsed[int(k)] = v
    log.info("[id-map] loaded %d image ids from %s", len(parsed), p)
    return IdMap(parsed)
