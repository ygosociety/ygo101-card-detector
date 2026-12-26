# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Neuron / Master Duel deck exports: image preprocessing for the grid slicer.

The card rows of a deck export are small, so each block of rows (a band) is cropped and
upscaled before it is sliced into cards (one whole-card crop each). That is only about resolution: every slot also
carries its corners in the ORIGINAL image's pixels, so clients can place the cards themselves.

The detector's contract is cards + positions: what a block of rows means (Main / Extra / Side)
is the client's call, so the bands are only numbered, top to bottom.
No FastAPI here, so the geometry is testable on its own.
"""

from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np

CARDS_PER_ROW = 10  # Neuron uses 10 cards per row
TARGET_CARD_W = 150  # px: the card width the classifier should see after upscaling
MAX_SCALED_PIXELS = 24_000_000  # an export is enlarged to at most this many pixels in all
CARD_ASPECT = 1.46  # card height / width
ROW_PITCH = 1.42  # one grid row (card + its frame) / column width, measured on Master Duel exports
STRIP_STD = 8.0  # a column strip row with a pixel std above this shows part of a card
SEPARATOR_STD = 4.0  # a whole image row with a std under this is uniform: a line or background
MAX_GAP = 0.1  # x ROW_PITCH: a shorter dip inside a column (dark art) is still the same card

Corners = list[tuple[float, float]]
Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 (x1, y1 exclusive)

class NeuronSection(TypedDict):
    band: int         # 0-based, top to bottom (at most 3)
    img: np.ndarray   # the section's rows, cropped and upscaled (BGR)
    y0: int           # first row of the crop in the original image
    scale: int        # upscale factor: original px = crop px / scale (both axes)

class Slot(TypedDict):
    crop: np.ndarray  # BGR crop of one whole card (in the upscaled section image)
    rect: Rect

def card_bands(row_vars: np.ndarray, start_row: int, min_height: int,
               threshold: float = STRIP_STD ** 2) -> list[tuple[int, int]]:
    """(first, last) row of each run of rows with row_vars > threshold, at least min_height tall."""
    h = len(row_vars)
    bands: list[tuple[int, int]] = []
    in_band, start = False, 0
    for y in range(start_row, h):
        is_card = bool(row_vars[y] > threshold)
        if is_card and not in_band:
            in_band, start = True, y
        elif not is_card and in_band:
            if y - start >= min_height:
                bands.append((start, y - 1))
            in_band = False
    if in_band and h - start >= min_height:
        bands.append((start, h - 1))
    return bands

def column_bounds(w: int, cards_per_row: int = CARDS_PER_ROW) -> list[tuple[int, int]]:
    """(x0, x1) of each grid column: equal columns, the last one takes the remainder."""
    cw = w // cards_per_row
    return [(i * cw, (i + 1) * cw if i < cards_per_row - 1 else w) for i in range(cards_per_row)]

def column_runs(strip_std: np.ndarray, separator: np.ndarray, start_row: int, min_height: int,
                max_gap: int) -> list[tuple[int, int]]:
    """
    (first, last) row of each run of card rows in one column strip, at least min_height tall
    and ending at or after start_row (a run that starts above it is kept whole, so a card is
    never cut at start_row). A dip of at most max_gap rows is bridged unless it holds a
    separator row (a uniform line across the whole image, e.g. a section header's border).
    """
    runs: list[list[int]] = []
    for y0, y1 in card_bands(strip_std, 0, 1, threshold=STRIP_STD):
        if runs and y0 - runs[-1][1] - 1 <= max_gap and not separator[runs[-1][1] + 1 : y0].any():
            runs[-1][1] = y1
        else:
            runs.append([y0, y1])
    return [(a, b) for a, b in runs if b - a + 1 >= min_height and b >= start_row]

def card_cells(bgr: np.ndarray, cards_per_row: int = CARDS_PER_ROW, start_row: int = 0,
               min_height: int = 0) -> list[Rect]:
    """
    The rectangle of every card in a grid export, row by row, left to right.

    Each column of the grid is looked at on its own: a row of a column strip is part of a card
    when its pixels vary (card art, frame, text box) and background when they are flat. So a
    row holding one card is found like a full one, and a card's plain name bar or text box does
    not split it. A column's run of card rows is round(height / row pitch) cards stacked on each
    other; columns with no run (empty grid slots) give no cell.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # A few rows at a time: std() makes a copy of all it is given.
    separator = np.concatenate([gray[y : y + 256].std(axis=1) for y in range(0, h, 256)]) < SEPARATOR_STD
    pitch = ROW_PITCH * (w // cards_per_row)
    min_h = max(min_height, int(pitch / 2))
    cells: list[Rect] = []
    for x0, x1 in column_bounds(w, cards_per_row):
        strip_std = gray[:, x0:x1].std(axis=1)
        for top, last in column_runs(strip_std, separator, start_row, min_h, int(MAX_GAP * pitch)):
            n = max(1, round((last - top + 1) / pitch))
            step = (last - top + 1) / n
            for k in range(n):
                y0 = top + round(k * step)
                y1 = top + round((k + 1) * step) if k < n - 1 else last + 1
                cells.append((x0, y0, x1, y1))
    # Row by row: a cell joins the row of the first cell above it that starts within half a pitch.
    cells.sort(key=lambda c: (c[1], c[0]))
    rows: list[list[Rect]] = []
    for c in cells:
        if rows and c[1] - rows[-1][0][1] < pitch / 2:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [c for row in rows for c in sorted(row)]

def detect_sections(bgr: np.ndarray) -> list[NeuronSection] | None:
    """
    Detect if the image is a Neuron app deck export.
    Returns one NeuronSection per block of card rows (up to 3; labelled main / extra / side top
    to bottom for older clients), or None if the image is not recognised as a Neuron export.

    Detection logic:
      - Neuron exports have a dark navy header in the top ~8% of the image.
      - Below the header, the cards are found per grid column (card_cells). Cards whose rows
        overlap form one block; past 3 blocks, the two largest gaps split them into 3. Each
        block is cropped and upscaled so the classifier sees cards at a useful resolution.
    """
    h, w = bgr.shape[:2]

    # ── 1. Dark header check ──────────────────────────────────────────────────
    header_rows = max(1, int(h * 0.08))
    header = cv2.cvtColor(bgr[:header_rows], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if header.mean() > 110:
        return None

    # ── 2. Every card after the header, then the blocks of rows they span ────
    cells = card_cells(bgr, start_row=header_rows, min_height=max(5, int(h * 0.04)))
    if not cells:
        return None
    regions: list[tuple[int, int]] = []
    for _, y0, _, y1 in sorted(cells, key=lambda c: c[1]):
        if regions and y0 <= regions[-1][1] + 1:
            regions[-1] = (regions[-1][0], max(regions[-1][1], y1 - 1))
        else:
            regions.append((y0, y1 - 1))

    # ── 3. Merge blocks into at most 3 sections ───────────────────────────────
    # A section may span several blocks separated by small gaps (rows with a gap between
    # them): the 2 largest gaps between blocks are the section boundaries.
    if len(regions) <= 3:
        merged: list[list[tuple[int, int]]] = [[r] for r in regions]
    else:
        gaps = sorted(
            [(regions[i + 1][0] - regions[i][1], i) for i in range(len(regions) - 1)],
            reverse=True,
        )
        split_indices = sorted(g[1] for g in gaps[:2])
        merged, prev = [], 0
        for s in split_indices:
            merged.append(regions[prev : s + 1])
            prev = s + 1
        merged.append(regions[prev:])
        merged = [g for g in merged if g]

    # ── 4. Crop and upscale each merged section ───────────────────────────────
    # An integer scale on both axes, so a crop pixel maps back exactly (to_original).
    card_w = w / CARDS_PER_ROW
    scale  = max(2, int(np.ceil(TARGET_CARD_W / card_w)))
    # A picture this large already shows its cards at a useful size.
    while scale > 1 and w * h * scale ** 2 > MAX_SCALED_PIXELS:
        scale -= 1

    sections: list[NeuronSection] = []
    for i, group in enumerate(merged[:3]):
        y0     = group[0][0]
        y1     = group[-1][1]
        crop   = bgr[y0 : y1 + 1, :]
        scaled = crop if scale == 1 else cv2.resize(crop, (w * scale, (y1 - y0 + 1) * scale),
                                                    interpolation=cv2.INTER_LANCZOS4)
        sections.append({"band": i, "img": scaled, "y0": y0, "scale": scale})

    return sections

def slice_section(section_img: np.ndarray, cards_per_row: int = CARDS_PER_ROW) -> list[Slot]:
    """
    Slice a Neuron deck section into cards: one slot (whole-card crop + its rectangle) per card
    (card_cells), none for empty grid slots.
    """
    return [{"crop": section_img[y0:y1, x0:x1], "rect": (x0, y0, x1, y1)}
            for x0, y0, x1, y1 in card_cells(section_img, cards_per_row)]

def to_original(rect: tuple[int, int, int, int], section: NeuronSection) -> Corners:
    """A rectangle in the upscaled section image → its corners in the original image's pixels."""
    x0, y0, x1, y1 = rect
    s, top = section["scale"], section["y0"]
    left, right = x0 / s, x1 / s
    upper, lower = top + y0 / s, top + y1 / s
    return [(left, upper), (right, upper), (right, lower), (left, lower)]
