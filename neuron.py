# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Neuron / Master Duel deck exports: image preprocessing for the grid slicer.

The card rows of a deck export are small, so each block of rows (a band) is cropped and
upscaled before it is sliced into card slots. That is only about resolution: every slot also
carries its corners in the ORIGINAL image's pixels, so clients can place the cards themselves.

The band labels ("main" | "extra" | "side", top to bottom) are kept for older clients; the
detector's contract is cards + positions, and what a block of rows means is the client's call.
No FastAPI here, so the geometry is testable on its own.
"""

from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np

SECTIONS = ["main", "extra", "side"]
HIGH_VAR = 600  # row pixel variance above this = card art, below = flat background
CARDS_PER_ROW = 10  # Neuron uses 10 cards per row
TARGET_CARD_W = 150  # px: the card width the classifier should see after upscaling
CARD_ASPECT = 1.46  # card height / width
# Bands of one card row stay within this many card heights (a row whose art and text box
# split into two bands is still one row; two rows of cards are never one).
ROW_MAX_CARDS_TALL = 1.25

# Four (x, y) points, clockwise from the top-left.
Corners = list[tuple[float, float]]


class NeuronSection(TypedDict):
    section: str      # 'main' | 'extra' | 'side'
    img: np.ndarray   # the section's rows, cropped and upscaled (BGR)
    y0: int           # first row of the crop in the original image
    scale: int        # upscale factor: original px = crop px / scale (both axes)


class Slot(TypedDict):
    crop: np.ndarray  # BGR crop of one card slot (in the upscaled section image)
    # The card's cell, x0, y0, x1, y1 in the section image (x1, y1 exclusive): its column of
    # its row of cards, one card tall (CARD_ASPECT x the column width) around the row's bands.
    # Low-variance parts of a card (a plain name bar or text box) are not in any band, and a
    # card's art and text box can come out as two bands: both crops get the same whole-card cell.
    rect: tuple[int, int, int, int]


def card_bands(row_vars: np.ndarray, start_row: int, min_height: int) -> list[tuple[int, int]]:
    """(first, last) row of each run of high-variance rows at least min_height tall."""
    h = len(row_vars)
    bands: list[tuple[int, int]] = []
    in_band, start = False, 0
    for y in range(start_row, h):
        is_card = bool(row_vars[y] > HIGH_VAR)
        if is_card and not in_band:
            in_band, start = True, y
        elif not is_card and in_band:
            if y - start >= min_height:
                bands.append((start, y - 1))
            in_band = False
    if in_band and h - start >= min_height:
        bands.append((start, h - 1))
    return bands


def detect_sections(bgr: np.ndarray) -> list[NeuronSection] | None:
    """
    Detect if the image is a Neuron app deck export.
    Returns one NeuronSection per deck zone,
    or None if the image is not recognised as a Neuron export.

    Detection logic:
      - Neuron exports have a dark navy header in the top ~8% of the image.
      - Below the header, card-art rows have high pixel variance; section-label
        rows (uniform background) have low variance.  We find 1–3 high-variance
        bands (Main / Extra / Side deck grids) and crop + upscale each one so
        the detector sees cards at a useful resolution.
    """
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    row_means = gray.mean(axis=1)   # shape (h,)
    row_vars  = gray.var(axis=1)    # shape (h,)

    # ── 1. Dark header check ──────────────────────────────────────────────────
    header_rows = max(1, int(h * 0.08))
    if row_means[:header_rows].mean() > 110:
        return None

    # ── 2. Find high-variance (card art) regions after the header ─────────────
    regions = card_bands(row_vars, int(h * 0.08), min_height=max(5, int(h * 0.04)))
    if len(regions) == 0:
        return None

    # ── 3. Merge card rows into deck sections (max 3: Main / Extra / Side) ────
    # Each deck section may span multiple card rows separated by small gaps.
    # Find the 2 largest inter-region gaps and use them as section boundaries.
    if len(regions) <= 3:
        # Each region is already a complete section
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

    sections: list[NeuronSection] = []
    for i, group in enumerate(merged[:3]):
        y0     = group[0][0]
        y1     = group[-1][1]
        crop   = bgr[y0 : y1 + 1, :]
        scaled = cv2.resize(crop, (w * scale, (y1 - y0 + 1) * scale),
                            interpolation=cv2.INTER_LANCZOS4)
        sections.append({"section": SECTIONS[i], "img": scaled, "y0": y0, "scale": scale})

    return sections


def slice_section(section_img: np.ndarray, cards_per_row: int = CARDS_PER_ROW) -> list[Slot]:
    """
    Slice a Neuron deck section into card slots.

    Detects card rows by row variance, then divides each row into
    cards_per_row equal columns. Returns one slot (crop + its rectangle) per card slot.
    """
    h, w = section_img.shape[:2]
    gray = cv2.cvtColor(section_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_regions = card_bands(gray.var(axis=1), 0, min_height=max(5, int(h * 0.05)))

    slots: list[Slot] = []
    card_w = w // cards_per_row
    card_h = CARD_ASPECT * card_w
    for (y0, y1), (top, bottom) in zip(row_regions, _card_rows(row_regions, card_w)):
        row_crop = section_img[y0 : y1 + 1, :]
        mid = (top + bottom + 1) / 2
        cell_top = max(0, round(mid - card_h / 2))
        cell_bottom = min(h, max(bottom + 1, round(mid + card_h / 2)))
        for i in range(cards_per_row):
            x0 = i * card_w
            x1 = x0 + card_w if i < cards_per_row - 1 else w
            slots.append({"crop": row_crop[:, x0:x1], "rect": (x0, min(cell_top, top), x1, cell_bottom)})

    return slots


def _card_rows(bands: list[tuple[int, int]], card_w: int) -> list[tuple[int, int]]:
    """
    Per band, the (first, last) row of the row of cards it belongs to. Consecutive bands are
    one row of cards while together they stay within ROW_MAX_CARDS_TALL card heights.
    """
    max_h = ROW_MAX_CARDS_TALL * CARD_ASPECT * card_w
    groups: list[list[tuple[int, int]]] = []
    for band in bands:
        if groups and band[1] - groups[-1][0][0] + 1 <= max_h:
            groups[-1].append(band)
        else:
            groups.append([band])
    return [(g[0][0], g[-1][1]) for g in groups for _ in g]


def to_original(rect: tuple[int, int, int, int], section: NeuronSection) -> Corners:
    """A rectangle in the upscaled section image → its corners in the original image's pixels."""
    x0, y0, x1, y1 = rect
    s, top = section["scale"], section["y0"]
    left, right = x0 / s, x1 / s
    upper, lower = top + y0 / s, top + y1 / s
    return [(left, upper), (right, upper), (right, lower), (left, lower)]
