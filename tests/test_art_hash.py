# SPDX-License-Identifier: AGPL-3.0-or-later
"""
The art lookup in front of the classifier (art_hash.py), without model weights: synthetic
"cards" with random art, an index built from them, and a counting stub classifier.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import art_hash
import card_ids
import detector

W, H = 130, 186
KNOWN = {101: "Alpha Dragon", 102: "Beta Knight", 103: "Gamma Spell"}


def card(seed: int) -> np.ndarray:
    """A BGR card: flat frame, random smooth art in the normal frame's art window."""
    rng = np.random.default_rng(seed)
    art = cv2.resize(rng.integers(0, 256, (9, 9, 3), dtype=np.uint8), (98, 97), interpolation=cv2.INTER_CUBIC)
    img = np.full((H, W, 3), 90, dtype=np.uint8)
    img[34:131, 16:114] = art
    return img


def corners(x: float = 0, y: float = 0, w: float = W, h: float = H) -> np.ndarray:
    """A box's corners in YOLO's order."""
    return np.array([[x + w, y + h], [x + w, y], [x, y], [x, y + h]], dtype=np.float32)


def write_index(prefix: Path, arts: dict[int, tuple[int, int, str]]) -> Path:
    """arts: image id -> (seed of the art, card id, name)."""
    hashes = []
    for seed, _, _ in arts.values():
        gray = cv2.cvtColor(card(seed), cv2.COLOR_BGR2GRAY)
        hashes.append(art_hash.phash(art_hash._art_patches(gray, corners(), 0, art_hash.LOOKS[0]))[0])
    np.stack(hashes).astype("<u8").tofile(prefix.with_name(prefix.name + ".bin"))
    prefix.with_name(prefix.name + ".json").write_text(json.dumps({
        "image_ids": list(arts), "card_ids": [a[1] for a in arts.values()],
        "pendulum": [0] * len(arts), "names": [a[2] for a in arts.values()]}))
    return prefix


@pytest.fixture()
def prefix(tmp_path: Path) -> Path:
    return write_index(tmp_path / "idx", {i: (i, i, n) for i, n in KNOWN.items()})


class CountingClassifier:
    """Answers every crop with the same card and counts the crops."""

    def __init__(self) -> None:
        self.crops = 0

    def __call__(self, images: list[object], *, top_k: int, batch_size: int) -> list[list[dict[str, object]]]:
        self.crops += len(images)
        return [[{"label": "Vit-Card-999", "score": 0.8}, {"label": "Other-998", "score": 0.1}][:top_k] for _ in images]


class _Boxes:
    def __init__(self, boxes: list[np.ndarray], shape: tuple[int, ...]) -> None:
        import torch
        self.xyxyxyxyn = torch.tensor(np.stack(boxes) / [shape[1], shape[0]], dtype=torch.float32)
        self.xywhr = torch.tensor([[0.0, 0.0, W, H, 0.0]] * len(boxes))


def scan(monkeypatch: pytest.MonkeyPatch, images: list[np.ndarray],
         index: art_hash.ArtIndex | None) -> tuple[list[detector.Card], int]:
    """detect() on the cards laid side by side: (cards, crops the classifier got)."""
    sheet = np.hstack(images)
    boxes = _Boxes([corners(x=i * W) for i in range(len(images))], sheet.shape)

    class Yolo:
        def predict(self, **_kw: object) -> list[object]:
            return [type("Result", (), {"obb": boxes})()]

    classifier = CountingClassifier()
    monkeypatch.setattr(detector, "_models", {"yolo": Yolo(), "classifier": classifier, "configs": {},
                                              "device": "cpu", "art_index": index})
    return detector.detect(sheet)["cards"], classifier.crops


def test_only_cards_without_a_sure_art_go_to_the_classifier(monkeypatch: pytest.MonkeyPatch, prefix: Path) -> None:
    index = art_hash.load(card_ids.IdMap(), prefix)
    cards, crops = scan(monkeypatch, [card(101), card(777), card(103)], index)  # 777 is a new card
    assert [(c["name"], c["card_id"], c["image_id"]) for c in cards] == [
        ("Alpha Dragon", 101, 101), ("Vit Card", 999, 999), ("Gamma Spell", 103, 103)]
    assert crops == 1
    assert [c["box"] for c in cards] == [1, 2, 3]
    assert [c["corners"][2][0] for c in cards] == [0, W, 2 * W]
    # same fields either way; an art match is over any default floor and has no runners-up
    assert len({frozenset(c) for c in cards}) == 1
    assert 75 <= cards[0]["conf"] <= 100
    assert cards[0]["top_k"] == [{"name": "Alpha Dragon", "conf": cards[0]["conf"]}]


@pytest.mark.parametrize("turned", [None, cv2.ROTATE_180])
def test_an_upside_down_card_matches_and_its_crop_is_upright(
        monkeypatch: pytest.MonkeyPatch, prefix: Path, turned: int | None) -> None:
    img = card(102) if turned is None else cv2.rotate(card(102), turned)
    cards, crops = scan(monkeypatch, [img], art_hash.load(card_ids.IdMap(), prefix))
    assert (cards[0]["card_id"], crops) == (102, 0)
    upright = cv2.cvtColor(cv2.resize(card(102), (224, 224)), cv2.COLOR_BGR2RGB)
    assert np.abs(cards[0]["crop"].astype(int) - upright).mean() < 12


def test_grid_slices_use_the_art_first_too(monkeypatch: pytest.MonkeyPatch, prefix: Path) -> None:
    classifier = CountingClassifier()
    monkeypatch.setattr(detector, "_models", {"yolo": None, "classifier": classifier, "configs": {}, "device": "cpu",
                                              "art_index": art_hash.load(card_ids.IdMap(), prefix)})
    out = detector.classify_crops([card(777), card(102)], min_conf=15.0)
    assert [(c["card_id"], c["index"]) for c in out] == [(999, 0), (102, 1)]
    assert classifier.crops == 1


def test_a_box_a_few_percent_too_big_still_matches(prefix: Path) -> None:
    index = art_hash.load(card_ids.IdMap(), prefix)
    assert index is not None
    gray = cv2.cvtColor(cv2.copyMakeBorder(card(101), 20, 20, 20, 20, cv2.BORDER_CONSTANT), cv2.COLOR_BGR2GRAY)
    hit = art_hash.match(gray, corners(20 - 6, 20 - 7, W * 1.04, H * 1.04), index)
    assert hit is not None and hit.label == "Alpha-Dragon-101"


def test_an_art_two_cards_share_goes_to_the_classifier_but_two_arts_of_one_card_do_not(tmp_path: Path) -> None:
    shared = write_index(tmp_path / "shared", {101: (5, 101, "A"), 102: (5, 102, "B"), 103: (6, 103, "C")})
    alts = write_index(tmp_path / "alts", {101: (5, 101, "A"), 102: (5, 101, "A"), 103: (6, 103, "C")})
    gray = cv2.cvtColor(card(5), cv2.COLOR_BGR2GRAY)
    a, b = art_hash.load(card_ids.IdMap(), shared), art_hash.load(card_ids.IdMap(), alts)
    assert a is not None and b is not None
    assert art_hash.match(gray, corners(), a) is None
    assert art_hash.match(gray, corners(), b) is not None


def test_card_ids_come_from_the_id_map_and_unknown_arts_are_left_out(prefix: Path) -> None:
    index = art_hash.load(card_ids.IdMap({101: 7, 102: 102}), prefix)
    assert index is not None
    assert (index.cards.tolist(), index.labels) == ([7, 102], ["Alpha-Dragon-101", "Beta-Knight-102"])


@pytest.mark.parametrize("breakage", ["missing", "switched off", "no .bin", "short .bin", "bad json"])
def test_without_a_usable_index_every_card_goes_to_the_classifier(
        monkeypatch: pytest.MonkeyPatch, prefix: Path, breakage: str) -> None:
    if breakage == "missing":
        prefix = prefix.with_name("other")
    elif breakage == "switched off":
        monkeypatch.setenv("YGO_FAST_SCAN", "false")
    elif breakage == "no .bin":
        prefix.with_name("idx.bin").unlink()
    elif breakage == "short .bin":
        prefix.with_name("idx.bin").write_bytes(b"\0" * 32)
    else:
        prefix.with_name("idx.json").write_text("{")
    index = art_hash.load(card_ids.IdMap(), prefix)
    assert index is None
    cards, crops = scan(monkeypatch, [card(101), card(102)], index)
    assert ([c["card_id"] for c in cards], crops) == ([999, 999], 2)
    assert len(cards[0]["top_k"]) == 2


def test_hamming_counts_every_bit() -> None:
    zeros, ones = np.zeros((1, 4), dtype=np.uint64), np.full((1, 4), 2**64 - 1, dtype=np.uint64)
    assert art_hash._hamming(zeros, np.concatenate([zeros, ones])).tolist() == [[0, 256]]


def _peak_bytes(monkeypatch: pytest.MonkeyPatch, gray: np.ndarray, box: np.ndarray, index: art_hash.ArtIndex) -> tuple[art_hash.Hit | None, int]:
    """(match(), bytes of the largest picture sampled for the box)."""
    sizes = [0]
    real = cv2.warpPerspective

    def warp(src: np.ndarray, m: np.ndarray, dsize: tuple[int, int], **kw: object) -> np.ndarray:
        sizes.append(dsize[0] * dsize[1] * 4)  # float32 afterwards
        return real(src, m, dsize, **kw)

    monkeypatch.setattr(cv2, "warpPerspective", warp)
    return art_hash.match(gray, box, index), max(sizes)


def test_a_huge_card_is_shrunk_first_and_still_matches(monkeypatch: pytest.MonkeyPatch, prefix: Path) -> None:
    index = art_hash.load(card_ids.IdMap(), prefix)
    assert index is not None
    gray = cv2.resize(cv2.cvtColor(card(102), cv2.COLOR_BGR2GRAY), (W * 40, H * 40))  # 7,440 px tall
    hit, peak = _peak_bytes(monkeypatch, gray, corners(w=W * 40, h=H * 40), index)
    assert hit is not None and hit.label == "Beta-Knight-102"
    assert peak < 8 * 2**20


@pytest.mark.parametrize("box", [
    corners(w=20, h=7000), corners(w=7000, h=20),                    # long and thin
    corners(w=300, h=300), corners(w=0, h=0), corners(w=130, h=0),   # square, no size
    corners(x=-5000), corners(x=1e9, y=1e9), corners(w=1e9, h=1.46e9),  # outside the picture
    np.full((4, 2), np.nan, dtype=np.float32), np.full((4, 2), np.inf, dtype=np.float32),
])
def test_a_box_that_cannot_be_a_card_is_never_sampled(
        monkeypatch: pytest.MonkeyPatch, prefix: Path, box: np.ndarray) -> None:
    index = art_hash.load(card_ids.IdMap(), prefix)
    assert index is not None
    gray = np.zeros((7000, 7000), dtype=np.uint8)
    assert _peak_bytes(monkeypatch, gray, box, index) == (None, 0)
