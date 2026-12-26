# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Neuron export preprocessing (neuron.py): the band crop + upscale is only about resolution,
so every card slot must map back to where that card is in the ORIGINAL image.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import neuron

RNG_SEED = 7


def _flat(n: int, w: int, value: int) -> np.ndarray:
    return np.full((n, w, 3), value, np.uint8)


def _cards_row(rng: np.random.Generator, n: int, w: int, colours: list[tuple[int, int, int]]) -> np.ndarray:
    """One row of 10 cards: noise (high variance, like card art) plus a solid colour patch per card."""
    row = rng.integers(0, 256, size=(n, w, 3), dtype=np.uint8)
    cw = w // neuron.CARDS_PER_ROW
    for i, c in enumerate(colours):
        row[n // 3 : 2 * n // 3, i * cw + cw // 4 : i * cw + 3 * cw // 4] = c
    return row


def _export(w: int = 400) -> tuple[np.ndarray, dict[tuple[int, int, int], tuple[int, int, int, int]]]:
    """
    A Neuron-style export: dark header, Main (2 rows), Extra (1 row), Side (1 row), each card
    with its own colour. Returns the image and, per colour, the card's rectangle
    (x0, y0, x1, y1, exclusive) in the image.
    """
    rng = np.random.default_rng(RNG_SEED)
    cw = w // neuron.CARDS_PER_ROW
    where: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
    parts: list[np.ndarray] = []
    y = 0

    def add(part: np.ndarray, cards: list[tuple[int, int, int]] | None = None) -> None:
        nonlocal y
        if cards:
            for i, c in enumerate(cards):
                where[c] = (i * cw, y, (i + 1) * cw, y + part.shape[0])
        parts.append(part)
        y += part.shape[0]

    k = 0

    def colours() -> list[tuple[int, int, int]]:
        nonlocal k
        out = [(10 + 7 * (k + i) % 240, 200 - 3 * (k + i), 40 + 5 * (k + i)) for i in range(10)]
        k += 10
        return out

    add(_flat(80, w, 20))                       # header + margin
    for _ in range(2):                          # main: two rows 6 px apart
        cs = colours(); add(_cards_row(rng, 56, w, cs), cs); add(_flat(6, w, 60))
    add(_flat(60, w, 60))                       # "Extra Deck" header bar
    cs = colours(); add(_cards_row(rng, 56, w, cs), cs)
    add(_flat(66, w, 60))                       # "Side Deck" header bar
    cs = colours(); add(_cards_row(rng, 56, w, cs), cs)
    add(_flat(40, w, 60))
    return np.concatenate(parts, axis=0), where


def test_sections_keep_the_crop_origin_and_an_integer_scale() -> None:
    img, _ = _export()
    sections = neuron.detect_sections(img)
    assert sections is not None
    assert [s["band"] for s in sections] == [0, 1, 2]
    for s in sections:
        assert s["scale"] >= 2
        # The upscaled image is exactly scale x the original rows it came from.
        assert s["img"].shape[1] == img.shape[1] * s["scale"]
        assert s["img"].shape[0] % s["scale"] == 0
    assert [s["y0"] for s in sections] == [80, 80 + 2 * 62 + 60, 80 + 2 * 62 + 60 + 56 + 66]


def test_to_original_undoes_the_crop_and_upscale() -> None:
    section: neuron.NeuronSection = {"band": 1, "img": np.zeros((1, 1, 3), np.uint8), "y0": 300, "scale": 4}
    assert neuron.to_original((40, 8, 80, 208), section) == [(10.0, 302.0), (20.0, 302.0), (20.0, 352.0), (10.0, 352.0)]


def test_every_slot_maps_back_onto_its_card_in_the_original_image() -> None:
    img, where = _export()
    sections = neuron.detect_sections(img)
    assert sections is not None
    seen = 0
    for sec in sections:
        for slot in neuron.slice_section(sec["img"]):
            corners = neuron.to_original(slot["rect"], sec)
            xs = [p[0] for p in corners]
            ys = [p[1] for p in corners]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            # The slot's colour patch (its centre) is the card that sits at those corners.
            crop = slot["crop"]
            colour = tuple(int(v) for v in crop[crop.shape[0] // 2, crop.shape[1] // 2])
            assert colour in where, "slot centre is not a card patch"
            cx0, cy0, cx1, cy1 = where[colour]
            assert x0 == pytest.approx(cx0, abs=1) and x1 == pytest.approx(cx1, abs=1)
            # One card tall (CARD_ASPECT x its width) around the card, never cut into it.
            assert y0 <= cy0 + 1 and y1 >= cy1 - 1
            assert (y0 + y1) / 2 == pytest.approx((cy0 + cy1) / 2, abs=2)
            assert y1 - y0 <= neuron.CARD_ASPECT * (cx1 - cx0) + 2
            # And the original image at the mapped centre has that colour too.
            mx, my = int((x0 + x1) / 2), int((y0 + y1) / 2)
            assert tuple(int(v) for v in img[my, mx]) == colour
            seen += 1
    assert seen == 40


def test_slots_stay_within_the_original_image() -> None:
    img, _ = _export(w=437)  # width not a multiple of 10: the last column takes the rest
    h, w = img.shape[:2]
    sections = neuron.detect_sections(img)
    assert sections is not None
    for sec in sections:
        slots = neuron.slice_section(sec["img"])
        assert slots
        for slot in slots:
            for x, y in neuron.to_original(slot["rect"], sec):
                assert 0 <= x <= w and 0 <= y <= h
        right = max(max(p[0] for p in neuron.to_original(s["rect"], sec)) for s in slots)
        assert right == pytest.approx(w)


# ── Master Duel style exports: whole cards, every row ─────────────────────────

NAVY = (60, 30, 10)  # BGR background of an empty grid slot


def _md_card(rng: np.random.Generator, cw: int, ch: int) -> np.ndarray:
    """
    One Master Duel grid cell: a textured frame around the card, a solid card frame, a flat
    name bar, noisy art, and a flat text box. The flat parts have low variance across a whole
    image row, which is what used to split a card into an art and a text band.
    """
    cell = rng.integers(60, 140, size=(ch, cw, 3), dtype=np.uint8)  # textured slot frame
    frames = [(40, 120, 200), (120, 160, 40), (150, 40, 160)]       # monster / spell / trap
    cell[3 : ch - 3, 3 : cw - 3] = frames[int(rng.integers(len(frames)))]  # card frame
    cell[6 : 6 + ch // 12, 6 : cw - 6] = (150, 170, 180)            # name bar
    art = slice(8 + ch // 12, int(ch * 0.68)), slice(8, cw - 8)
    cell[art] = rng.integers(0, 256, size=(art[0].stop - art[0].start, cw - 16, 3), dtype=np.uint8)
    cell[int(ch * 0.7) : ch - 7, 6 : cw - 6] = (200, 225, 235)      # text box
    return cell


def _md_header_bar(rng: np.random.Generator, w: int, n: int = 40) -> np.ndarray:
    """A section header: bright border lines around a dark left-to-right gradient, with text."""
    bar = np.zeros((n, w, 3), np.uint8)
    bar[:] = np.linspace(10, 60, w, dtype=np.uint8)[None, :, None]
    bar[n // 3 : 2 * n // 3, 10 : w // 4] = rng.integers(0, 256, size=(2 * n // 3 - n // 3, w // 4 - 10, 3))
    bar[:3] = bar[-3:] = 230
    return bar


def _md_export(sections: list[int], w: int = 1000) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """
    A Master Duel deck export with the given card count per section (10 per row, the last row
    partly empty). Returns the image and every card's rectangle (x0, y0, x1, y1 exclusive).
    """
    rng = np.random.default_rng(RNG_SEED)
    cw = w // neuron.CARDS_PER_ROW
    ch = round(neuron.ROW_PITCH * cw)
    parts = [_flat(60, w, 20)]
    y = 60
    cards: list[tuple[int, int, int, int]] = []
    for count in sections:
        bar = _md_header_bar(rng, w)
        parts.append(bar)
        y += bar.shape[0]
        for row in range(-(-count // neuron.CARDS_PER_ROW)):
            line = np.empty((ch, w, 3), np.uint8)
            line[:] = NAVY
            for col in range(min(neuron.CARDS_PER_ROW, count - row * neuron.CARDS_PER_ROW)):
                line[:, col * cw : (col + 1) * cw] = _md_card(rng, cw, ch)
                cards.append((col * cw, y, (col + 1) * cw, y + ch))
            parts.append(line)
            y += ch
    parts.append(np.full((80, w, 3), NAVY, np.uint8))
    return np.concatenate(parts, axis=0), cards


def _found_cards(img: np.ndarray) -> list[tuple[float, float, float, float]]:
    sections = neuron.detect_sections(img)
    assert sections is not None
    out = []
    for sec in sections:
        for slot in neuron.slice_section(sec["img"]):
            xs, ys = zip(*neuron.to_original(slot["rect"], sec))
            out.append((min(xs), min(ys), max(xs), max(ys)))
    return out


def _assert_one_whole_crop_per_card(img: np.ndarray, truth: list[tuple[int, int, int, int]]) -> None:
    found = _found_cards(img)
    assert len(found) == len(truth)
    for got, want in zip(sorted(found, key=lambda r: (r[1], r[0])), sorted(truth, key=lambda r: (r[1], r[0]))):
        assert got == pytest.approx(want, abs=2), (got, want)


@pytest.mark.parametrize("sections", [
    [41, 15, 15],   # a lone last Main row (as in a real export)
    [40, 15, 15],   # full rows, half-full Extra/Side rows
    [31, 8, 3],     # rows of different counts, a lone card row
    [60, 11, 1],    # six Main rows, a lone Extra card, a lone Side card
])
def test_md_export_every_card_is_one_whole_crop(sections: list[int]) -> None:
    img, truth = _md_export(sections)
    _assert_one_whole_crop_per_card(img, truth)


@pytest.mark.parametrize("sections", [[40], [40, 15], [41, 15, 15]])
def test_md_export_one_to_three_blocks(sections: list[int]) -> None:
    img, truth = _md_export(sections)
    found = neuron.detect_sections(img)
    assert found is not None
    assert [s["band"] for s in found] == list(range(len(sections)))
    assert [len(neuron.slice_section(s["img"])) for s in found] == sections
    _assert_one_whole_crop_per_card(img, truth)


def test_card_cells_lone_last_row_and_empty_slots() -> None:
    """card_cells on its own: a 3-card row under a full one, empty slots give no cell."""
    rng = np.random.default_rng(RNG_SEED)
    w, cw = 500, 50
    ch = round(neuron.ROW_PITCH * cw)
    grid = np.empty((2 * ch + 20, w, 3), np.uint8)
    grid[:] = NAVY
    for col in range(10):
        grid[10 : 10 + ch, col * cw : (col + 1) * cw] = _md_card(rng, cw, ch)
    for col in range(3):
        grid[10 + ch : 10 + 2 * ch, col * cw : (col + 1) * cw] = _md_card(rng, cw, ch)
    cells = neuron.card_cells(grid)
    assert cells == [(c * cw, 10, (c + 1) * cw, 10 + ch) for c in range(10)] + \
                    [(c * cw, 10 + ch, (c + 1) * cw, 10 + 2 * ch) for c in range(3)]


def test_column_runs_bridge_a_dark_dip_but_not_a_separator() -> None:
    std = np.zeros(200)
    std[10:60] = std[63:110] = std[120:180] = 30.0
    separator = np.zeros(200, bool)
    assert neuron.column_runs(std, separator, 0, 20, 5) == [(10, 109), (120, 179)]
    separator[61] = True  # a uniform line across the image: two cards, not one
    assert neuron.column_runs(std, separator, 0, 20, 5) == [(10, 59), (63, 109), (120, 179)]
    # a run must end at or after start_row; one starting above it is kept whole
    assert neuron.column_runs(std, separator, 100, 20, 5) == [(63, 109), (120, 179)]


# ── real Master Duel screenshots (local only, never in this repo) ─────────────

# The screenshots are not published. Put them in bench/regression-local/ (gitignored) or point
# YGO_REGRESSION_DIR at a folder holding them; without them these tests are skipped.
REGRESSION = Path(os.environ.get("YGO_REGRESSION_DIR") or Path(__file__).resolve().parent.parent / "bench" / "regression-local")
# Cards per grid row, top to bottom (Main, Extra, Side), read off the screenshots.
ROWS = {
    "md-de-41-15-15.jpg": [10, 10, 10, 10, 1, 10, 5, 10, 5],
    "md-en-40-15-15.jpg": [10, 10, 10, 10, 10, 5, 10, 5],
}


@pytest.mark.parametrize("name", sorted(ROWS))
def test_master_duel_screenshot_one_crop_per_card_no_row_missed(name: str) -> None:
    if not (REGRESSION / name).is_file():
        pytest.skip(f"local screenshot {name} not present (not published)")
    img = cv2.imread(str(REGRESSION / name))
    assert img is not None
    found = _found_cards(img)
    assert len(found) == sum(ROWS[name])
    h, w = img.shape[:2]
    cw = w / neuron.CARDS_PER_ROW
    # Group by row: every grid row is there with its card count, left-aligned columns.
    rows: list[list[tuple[float, float, float, float]]] = []
    for r in sorted(found, key=lambda r: (r[1], r[0])):
        if rows and abs(r[1] - rows[-1][0][1]) < cw / 2:
            rows[-1].append(r)
        else:
            rows.append([r])
    assert [len(r) for r in rows] == ROWS[name]
    for row in rows:
        assert [round(r[0] / cw) for r in sorted(row)] == list(range(len(row)))
        for x0, y0, x1, y1 in row:
            # one whole card each: about one grid row tall (not an art or text band)
            assert y1 - y0 == pytest.approx(neuron.ROW_PITCH * cw, rel=0.06)
    # rows do not overlap
    for a, b in zip(rows, rows[1:]):
        assert max(r[3] for r in a) <= min(r[1] for r in b) + 1


def test_a_large_export_is_not_enlarged_past_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    img, truth = _md_export([41, 15, 15])
    h, w = img.shape[:2]
    monkeypatch.setattr(neuron, "MAX_SCALED_PIXELS", w * h * 4 - 1)
    found = neuron.detect_sections(img)
    assert found is not None
    assert [s["scale"] for s in found] == [1, 1, 1]
    assert [len(neuron.slice_section(s["img"])) for s in found] == [41, 15, 15]
    _assert_one_whole_crop_per_card(img, truth)
