# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Card lookup by a perceptual hash of the card's ART, run before the ViT (detector.detect()).

The classifier costs a ViT pass per card. A 256-bit hash of the art window, compared with the
hashes of all known arts, names a clearly visible card in a few milliseconds. match() answers
only when the best art is near (distance <= MAX_DIST) AND clearly nearer than any other card's
art (margin >= MIN_MARGIN); every other card (blurred, foreign layout, not in the index, an art
two cards share) gets None and goes to the ViT as before.

Same hash and index files as the browser detector (web/src/arthash.ts, web/tools/arthash.py):
<prefix>.bin holds 4 little-endian uint64 per art, <prefix>.json the parallel lists image_ids,
card_ids, pendulum and names. web/tools/arthash.py builds both. The two must belong together, or
every name after the first difference is wrong: the .json carries the .bin's sha256, or (browser
releases) manifest.json beside them lists both. Without usable files, or with YGO_FAST_SCAN=false,
nothing is looked up and every card goes to the ViT.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np

import card_ids

log = logging.getLogger("ygo-detector")

INDEX_ENV = "YGO_ART_INDEX"
DEFAULT_INDEX = Path(__file__).parent / "index" / "idx"

MAX_DIST = int(os.getenv("YGO_ART_MAX_DIST", "64"))
MIN_MARGIN = int(os.getenv("YGO_ART_MIN_MARGIN", "16"))

# Longer / shorter side of a box that can be one whole card (a card is 1.46).
CARD_RATIO = (1.1, 2.0)
# How far a corner may lie outside the picture, as a share of the box's longer side.
_OVERHANG = 0.25
# The art is sampled at up to this many pixels per hash patch pixel (a card of about 1,350 px);
# a bigger card is shrunk first, so the size of a box never sets how much memory a lookup takes.
_MAX_SCALE = 8

_BITS = 256
_SIDE = 128  # art window side, before the 32x32 mean the hash is made of
# The art window as fractions of the card (x0, y0, x1, y1): normal frame, pendulum frame.
_ART = ((16 / 130, 34 / 186, 114 / 130, 131 / 186), (26 / 405, 106 / 591, 379 / 405, 367 / 591))
# The longer side of each art window, as a fraction of the card.
_SPAN = tuple(max(x1 - x0, y1 - y0) for x0, y0, x1, y1 in _ART)


class Look(NamedTuple):
    """One way to place the art window in a box: the box scaled about its centre, then shifts in hash patch pixels."""
    scale: float
    shifts: tuple[tuple[int, int], ...]


# The box as found, then a search for the boxes that are a few percent too big and off centre
# (typical for small cards in a tall image): 4 px are 2-3 % of the card's width or height.
LOOKS = (
    Look(1.0, ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))),
    Look(0.96, tuple((dx, dy) for dy in (0, 5, -5, 10, -10) for dx in (0, 4, -4))),
)

_k, _i = np.arange(16)[:, None], np.arange(32)[None]
_DCT = np.cos(np.pi * (2 * _i + 1) * _k / 64) * np.where(_k == 0, np.sqrt(1 / 32), np.sqrt(2 / 32))


class Hit(NamedTuple):
    label: str           # "Name-Words-<image_id>", as the classifier's labels
    score: float         # share of equal hash bits, 0-1
    rotation: int | None  # the cv2.ROTATE_* code that turns the box's crop upright, None = as it is


class ArtIndex(NamedTuple):
    hashes: tuple[np.ndarray, np.ndarray]   # (n, 4) uint64 per frame: normal, pendulum
    cards: np.ndarray                       # card id per art, normal frames first; negative = not in the id map
    labels: list[str]                       # classifier-style label per art, same order

    @property
    def entries(self) -> int:
        """Arts that can name a card."""
        return int((self.cards > 0).sum())


def phash(gray: np.ndarray) -> np.ndarray:
    """(..., 128, 128) grey patches -> (..., 4) uint64: signs of the 16x16 lowest DCT terms against their median."""
    means = gray.reshape(*gray.shape[:-2], 32, 4, 32, 4).mean((-1, -3))
    terms = (_DCT @ means @ _DCT.T).reshape(*gray.shape[:-2], _BITS)
    bits = terms > np.median(terms[..., 1:], -1, keepdims=True)
    return np.packbits(bits, axis=-1, bitorder="little").view("<u8")


def _hamming(q: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """(m, n) distances of (m, 4) and (n, 4) uint64 hashes. The four bit counts of a pair are added two at a time, faster than sum()."""
    pairs = np.bitwise_count(q[:, None] ^ hashes[None]).view("<u2")  # 2 x two counts of at most 64 each
    two = pairs[..., 0] + pairs[..., 1]
    return (two & 255) + (two >> 8)


def _sampling(long_side: float, span: float) -> int:
    """Pixels to sample per hash patch pixel, so no pixel of the art is skipped."""
    return max(1, int(np.ceil(long_side * span / _SIDE)))


def _region(gray: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """
    (picture, corners) to look a box up in: as given, or for a very big card its own part of the
    picture averaged down. None for a box that cannot be a whole card in the picture (wrong
    shape, no size, not finite, far outside).
    """
    import cv2

    if gray.size == 0 or not np.isfinite(corners).all():
        return None
    br, tr, tl, bl = corners.astype(np.float64)
    a = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    b = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    long_side, short_side = max(a, b), min(a, b)
    if short_side < 1 or not CARD_RATIO[0] <= long_side / short_side <= CARD_RATIO[1]:
        return None
    size = np.array(gray.shape[1::-1])
    low, high = corners.min(0), corners.max(0)
    if (low < -_OVERHANG * long_side).any() or (high > size + _OVERHANG * long_side).any():
        return None
    shrink = int(np.ceil(_sampling(long_side, max(_SPAN)) / _MAX_SCALE))
    if shrink == 1:
        return gray, corners
    x0, y0 = np.clip(np.floor(low), 0, size - 1).astype(int)
    x1, y1 = np.clip(np.ceil(high), 1, size).astype(int)
    w, h = max(1, (x1 - x0) // shrink), max(1, (y1 - y0) // shrink)
    part = cv2.resize(gray[y0:y0 + h * shrink, x0:x0 + w * shrink], (w, h), interpolation=cv2.INTER_AREA)
    return part, ((corners - [x0, y0]) / shrink).astype(np.float32)


def _sideways(corners: np.ndarray) -> bool:
    """Whether the card lies on its side in the box: cards are portrait."""
    _, tr, tl, bl = corners
    return bool(np.linalg.norm(bl - tl) < np.linalg.norm(tr - tl))


def _art_patches(gray: np.ndarray, corners: np.ndarray, frame: int, look: Look) -> np.ndarray:
    """
    (2 x shifts, 128, 128) patches of a box's art window, for both upright orientations.
    corners as YOLO orders them (bottom right, top right, top left, bottom left of the crop).
    """
    import cv2

    centre = corners.mean(0)
    br, tr, tl, bl = centre + (corners - centre) * look.scale
    width, height = np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)
    # The longer side is vertical, either end up.
    quads = ((bl, tl, tr, br), (tr, br, bl, tl)) if _sideways(corners) else ((tl, tr, br, bl), (br, bl, tl, tr))
    x0, y0, x1, y1 = _ART[frame]
    scale = min(_MAX_SCALE, _sampling(max(width, height), _SPAN[frame]))
    pad = max(abs(v) for shift in look.shifts for v in shift)
    side = _SIDE + 2 * pad

    def to_px(x: float, y: float) -> tuple[float, float]:  # card fraction -> pixel of the sampled patch
        return (((x - x0) / (x1 - x0) * _SIDE + pad) * scale - 0.5, ((y - y0) / (y1 - y0) * _SIDE + pad) * scale - 0.5)

    src = np.array([to_px(0, 0), to_px(1, 0), to_px(1, 1), to_px(0, 1)], dtype=np.float32)
    patches = []
    for quad in quads:
        m = cv2.getPerspectiveTransform(src, np.array(quad, dtype=np.float32) - 0.5)
        p = cv2.warpPerspective(gray, m, (side * scale, side * scale), borderMode=cv2.BORDER_REPLICATE,
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)
        if scale > 1:
            p = p.reshape(side, scale, side, scale).mean((1, 3))
        patches += [p[pad + dy:pad + dy + _SIDE, pad + dx:pad + dx + _SIDE] for dx, dy in look.shifts]
    return np.stack(patches)


def nearest(gray: np.ndarray, corners: np.ndarray, index: ArtIndex,
            look: Look = LOOKS[0]) -> tuple[int, int, int, bool]:
    """(art position, distance, margin to the nearest art of a DIFFERENT card, other end up) for a box in a grey image."""
    per_frame = []
    for frame, hashes in enumerate(index.hashes):
        q = phash(_art_patches(gray, corners, frame, look))
        per_frame.append(_hamming(q, hashes))
    d = np.concatenate(per_frame, axis=1)
    best = d.min(0)
    k = int(best.argmin())
    others = best[index.cards != index.cards[k]]
    margin = int(others.min()) - int(best[k]) if len(others) else _BITS
    return k, int(best[k]), margin, int(d[:, k].argmin()) >= len(look.shifts)


def match(gray: np.ndarray, corners: np.ndarray, index: ArtIndex) -> Hit | None:
    """The card in a box (YOLO-ordered corners, in pixels of the grey image), or None when the ViT must decide."""
    import cv2

    region = _region(gray, corners)
    if region is None:
        return None
    for look in LOOKS:
        k, dist, margin, other_end = nearest(*region, index, look)
        if dist <= MAX_DIST and margin >= MIN_MARGIN:
            if index.cards[k] <= 0:  # surely an art the id map does not know
                return None
            if _sideways(corners):
                rotation = cv2.ROTATE_90_COUNTERCLOCKWISE if other_end else cv2.ROTATE_90_CLOCKWISE
            else:
                rotation = cv2.ROTATE_180 if other_end else None
            return Hit(index.labels[k], 1 - dist / _BITS, rotation)
    return None


def enabled() -> bool:
    return os.getenv("YGO_FAST_SCAN", "true").lower() not in ("false", "0", "no")


def _check_pair(path: Path, meta: dict[str, object], raw_bin: bytes, raw_json: bytes) -> None:
    """Refuse a .bin and .json that were not built together (see the module text)."""
    sha_bin = hashlib.sha256(raw_bin).hexdigest()
    if "bin_sha256" in meta:
        ok = meta["bin_sha256"] == sha_bin
    else:
        manifest = path.with_name("manifest.json")
        if not manifest.exists():
            raise ValueError("no bin_sha256 in the .json and no manifest.json beside it")
        files = json.loads(manifest.read_text())["files"]
        ok = (files["hashBin"]["sha256"], files["hashMeta"]["sha256"]) == (sha_bin, hashlib.sha256(raw_json).hexdigest())
    if not ok:
        raise ValueError("the .bin and .json files do not belong together")


def load(id_map: card_ids.IdMap, prefix: Path | None = None) -> ArtIndex | None:
    """
    The art index, or None (every card goes to the ViT) when it is switched off, missing or unreadable.

    Card ids come from the id map, as for the classifier's labels. An art the map does not know
    never names a card, but stays: a card that shares its picture must still count as ambiguous.
    """
    if not enabled():
        log.info("[art-hash] off (YGO_FAST_SCAN)")
        return None
    path = prefix or Path(os.getenv(INDEX_ENV) or DEFAULT_INDEX)
    try:
        raw_json = path.with_name(path.name + ".json").read_bytes()
        raw_bin = path.with_name(path.name + ".bin").read_bytes()
        meta = json.loads(raw_json)
        _check_pair(path, meta, raw_bin, raw_json)
        hashes = np.frombuffer(raw_bin, "<u8").reshape(-1, 4)
        images, names = meta["image_ids"], meta["names"]
        pendulum = np.array(meta["pendulum"], dtype=bool)
        cards = np.array([(id_map.card_id(i) or -i) if len(id_map) else c
                          for i, c in zip(images, meta["card_ids"], strict=True)], dtype=np.int64)
        if not len(hashes) == len(images) == len(names) == len(pendulum):
            raise ValueError("the lists have different lengths")
        if not (cards > 0).any():
            raise ValueError("no usable art")
        order = [np.flatnonzero(pendulum == p) for p in (False, True)]
        both = np.concatenate(order)
        labels = [f"{names[i].replace(' ', '-')}-{images[i]}" for i in both]
        np.bitwise_count(hashes[:1])  # numpy >= 2
    except FileNotFoundError as e:
        log.info("[art-hash] no index (%s): every card goes to the classifier", e.filename)
        return None
    except Exception as e:  # whatever is wrong with the files, the scanner must start without them
        log.warning("[art-hash] index %s not usable (%s): every card goes to the classifier", path, e)
        return None
    index = ArtIndex((hashes[order[0]], hashes[order[1]]), cards[both], labels)
    log.info("[art-hash] %d arts loaded from %s, %d more not in the id map", index.entries, path, len(both) - index.entries)
    return index
