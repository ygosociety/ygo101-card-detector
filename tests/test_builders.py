# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline tests for the dataset/index builders. All network access is stubbed."""

from __future__ import annotations

import io
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import build_dataset
import builder_common


# ── slug ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "name, expected",
    [
        ("Dark Magician", "Dark-Magician"),
        ("Blue-Eyes White Dragon", "Blue-Eyes-White-Dragon"),
        ("Ash Blossom & Joyous Spring", "Ash-Blossom-Joyous-Spring"),
        ("  !!Pot of Greed!!  ", "Pot-of-Greed"),
        ("Number 39: Utopia", "Number-39-Utopia"),
        ("", ""),
    ],
)
def test_slug(name: str, expected: str) -> None:
    assert builder_common.slug(name) == expected


def test_builders_share_common_helpers() -> None:
    assert build_dataset.slug is builder_common.slug
    assert build_dataset.fetch_cards is builder_common.fetch_cards
    assert build_dataset.download_one is builder_common.download_one


# ── fetch_cards ───────────────────────────────────────────────────────────────

class _FakeResponse(io.BytesIO):
    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_fetch_cards_parses_json_array(monkeypatch: pytest.MonkeyPatch) -> None:
    cards = [
        {"id": 46986414, "name": "Dark Magician", "card_images": [{"id": 46986414}, {"id": 46986415}]},
        {"id": 89631139, "name": "Blue-Eyes White Dragon", "card_images": [{"id": 89631139}]},
    ]
    seen: list[urllib.request.Request] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        seen.append(req)
        return _FakeResponse(json.dumps(cards).encode())

    monkeypatch.setattr(builder_common.urllib.request, "urlopen", fake_urlopen)
    assert builder_common.fetch_cards() == cards
    assert [r.full_url for r in seen] == [builder_common.API_URL]
    # urllib's default agent gets 403 from the API's bot filter (empty id map in prod)
    assert seen[0].get_header("User-agent") == builder_common.USER_AGENT


def test_fetch_cards_rejects_non_list_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        builder_common.urllib.request, "urlopen",
        lambda url, timeout=None: _FakeResponse(b'{"error": "rate limited"}'),
    )
    with pytest.raises(ValueError, match="unexpected card list payload"):
        builder_common.fetch_cards()


# ── download_one ──────────────────────────────────────────────────────────────

def test_download_one_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    def fake_retrieve(url: str, dest: str) -> None:
        calls.append((url, dest))
        Path(dest).write_bytes(b"jpeg")

    monkeypatch.setattr(builder_common.urllib.request, "urlretrieve", fake_retrieve)
    dest = tmp_path / "123.jpg"
    assert builder_common.download_one(123, dest) is True
    assert calls == [(f"{builder_common.CDN_BASE}/123.jpg", str(dest))]


def test_download_one_uses_non_empty_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail_retrieve(url: str, dest: str) -> None:
        raise AssertionError("must not download a cached image")

    monkeypatch.setattr(builder_common.urllib.request, "urlretrieve", fail_retrieve)
    dest = tmp_path / "123.jpg"
    dest.write_bytes(b"cached")
    assert builder_common.download_one(123, dest) is True


def test_download_one_logs_and_returns_false_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken_retrieve(url: str, dest: str) -> None:
        Path(dest).write_bytes(b"part")  # partial file left behind
        raise urllib.error.URLError("Not Found")

    monkeypatch.setattr(builder_common.urllib.request, "urlretrieve", broken_retrieve)
    dest = tmp_path / "999.jpg"
    with caplog.at_level(logging.WARNING, logger="ygo-builder"):
        assert builder_common.download_one(999, dest) is False

    msg = caplog.text
    assert "999" in msg
    assert f"{builder_common.CDN_BASE}/999.jpg" in msg
    assert "Not Found" in msg
    assert not dest.exists(), "partial download must be removed"


# ── build_dataset ─────────────────────────────────────────────────────────────

def test_build_tasks_one_per_art_variant(tmp_path: Path) -> None:
    cards = [{"id": 1, "name": "Dark Magician", "card_images": [{"id": 46986414}, {"id": 46986415}]},
             {"id": 2, "name": "No Art"}]
    tasks = build_dataset.build_tasks(cards, tmp_path)
    assert tasks == [
        (46986414, tmp_path / "Dark-Magician-46986414.jpg", "Dark-Magician-46986414"),
        (46986415, tmp_path / "Dark-Magician-46986415.jpg", "Dark-Magician-46986415"),
    ]


def test_download_all_counts_failures(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_download(image_id: int, dest: Path) -> bool:
        if image_id == 2:
            return False
        dest.write_bytes(b"" if image_id == 3 else b"jpeg")  # 3: empty response
        return True

    monkeypatch.setattr(build_dataset, "download_one", fake_download)
    tasks = [(i, tmp_path / f"{i}.jpg", f"x-{i}") for i in (1, 2, 3)]
    assert build_dataset.download_all(tasks, workers=2) == (1, 2)
    assert not (tmp_path / "3.jpg").exists()


# ── build_index.load_batch ────────────────────────────────────────────────────

def test_load_batch_drops_unreadable_images(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from PIL import Image

    import build_index

    good = tmp_path / "1.jpg"
    Image.new("RGB", (32, 48), (200, 10, 10)).save(good)
    broken = tmp_path / "2.jpg"
    broken.write_bytes(b"not a jpeg")
    missing = tmp_path / "3.jpg"
    good_png = tmp_path / "4.jpg"
    Image.new("L", (10, 10)).save(good_png, format="PNG")

    batch = [
        (good, "Card-A-1", "Card A"),
        (broken, "Card-B-2", "Card B"),
        (missing, "Card-C-3", "Card C"),
        (good_png, "Card-D-4", "Card D"),
    ]
    with caplog.at_level(logging.WARNING, logger="ygo-builder"):
        images, labels, names = build_index.load_batch(batch)

    assert labels == ["Card-A-1", "Card-D-4"]
    assert names == ["Card A", "Card D"]
    assert len(images) == 2
    assert all(im.mode == "RGB" for im in images)
    assert images[0].size == (32, 48)
    assert "Card-B-2" in caplog.text and "Card-C-3" in caplog.text
