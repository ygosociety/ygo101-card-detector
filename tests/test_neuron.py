# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Neuron export preprocessing (neuron.py): the band crop + upscale is only about resolution,
so every card slot must map back to where that card is in the ORIGINAL image.
"""

from __future__ import annotations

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
    assert [s["section"] for s in sections] == ["main", "extra", "side"]
    for s in sections:
        assert s["scale"] >= 2
        # The upscaled image is exactly scale x the original rows it came from.
        assert s["img"].shape[1] == img.shape[1] * s["scale"]
        assert s["img"].shape[0] % s["scale"] == 0
    assert [s["y0"] for s in sections] == [80, 80 + 2 * 62 + 60, 80 + 2 * 62 + 60 + 56 + 66]


def test_to_original_undoes_the_crop_and_upscale() -> None:
    section: neuron.NeuronSection = {"section": "extra", "img": np.zeros((1, 1, 3), np.uint8), "y0": 300, "scale": 4}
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


def test_a_card_split_into_art_and_text_box_bands_is_one_whole_card_cell() -> None:
    """
    Master Duel exports: a card's plain name bar and text box have low variance, so its art
    and its text box come out as two bands. Both crops are kept (as before) but share one cell,
    and the next row of cards is still its own row.
    """
    rng = np.random.default_rng(RNG_SEED)
    w, cw = 400, 40  # card 40 x 58 px in the section image
    noise = lambda n: rng.integers(0, 256, size=(n, w, 3), dtype=np.uint8)  # noqa: E731
    rows = []
    for _ in range(2):  # name bar 8, art 30, gap 2, text box 12, name bar... then a 6 px row gap
        rows += [_flat(8, w, 60), noise(30), _flat(2, w, 60), noise(12), _flat(6 + 8, w, 60)]
    section_img = np.concatenate(rows, axis=0)
    slots = neuron.slice_section(section_img)
    assert len(slots) == 40  # 2 bands x 2 rows x 10 columns
    cells = sorted({s["rect"][1:4:2] for s in slots})
    assert len(cells) == 2, cells  # one cell per row of cards
    (t0, b0), (t1, b1) = cells
    assert b0 - t0 == pytest.approx(neuron.CARD_ASPECT * cw, abs=1)
    assert t0 <= 8 and b0 >= 52 and t1 <= 8 + 52 + 14 and b1 >= 66 + 52 - 8
    assert (t0 + b0) / 2 < (t1 + b1) / 2
