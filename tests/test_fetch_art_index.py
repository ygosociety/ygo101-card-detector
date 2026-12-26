# SPDX-License-Identifier: AGPL-3.0-or-later
"""The build step that copies a release's art index into index/."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import fetch_art_index


@pytest.fixture
def release(tmp_path: Path) -> Path:
    folder = tmp_path / "release"
    folder.mkdir()
    files = {"hashBin": ("idx.bin", b"\1" * 64), "hashMeta": ("idx.json", b'{"names": []}')}
    for name, data in files.values():
        (folder / name).write_bytes(data)
    (folder / "manifest.json").write_text(json.dumps({"files": {
        key: {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for key, (name, data) in files.items()}}))
    return folder


def test_copies_the_three_files_unchanged(release: Path, tmp_path: Path) -> None:
    out = tmp_path / "index"
    fetch_art_index.fetch(release.as_uri() + "/", out)
    assert {p.name for p in out.iterdir()} == {"idx.bin", "idx.json", "manifest.json"}
    assert all((out / p.name).read_bytes() == p.read_bytes() for p in release.iterdir())


@pytest.mark.parametrize("name", ["idx.bin", "idx.json", "manifest.json"])
@pytest.mark.parametrize("damage", ["missing", "changed", "cut"])
def test_writes_nothing_when_a_file_is_missing_or_wrong(
        release: Path, tmp_path: Path, name: str, damage: str) -> None:
    path, out = release / name, tmp_path / "index"
    data = path.read_bytes()
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(data[:-1] if damage == "cut" else b"x" + data[1:])
    with pytest.raises((OSError, ValueError, KeyError)):
        fetch_art_index.fetch(release.as_uri(), out)
    assert not out.exists()
