#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Copy the art index (idx.bin, idx.json, manifest.json) of a published browser detector release
into index/, for the detector's fast path (see art_hash.py). Build time only, about 1.1 MB.

Nothing is written unless both files match the sizes and checksums in the release's manifest.

Usage:
  python fetch_art_index.py https://<cdn>/models/card-detector/<version>
  python fetch_art_index.py <release url> --out /app/index
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import art_hash
from builder_common import USER_AGENT

_TIMEOUT = 60
_MAX_BYTES = 20 * 2**20  # the two files are about 1.1 MB


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
        data = r.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError(f"{url} is larger than {_MAX_BYTES} bytes")
    return bytes(data)


def fetch(release: str, out: Path) -> None:
    """Fetch the release's index files into `out`; raises, and writes nothing, when one is missing or wrong."""
    release = release.rstrip("/")
    raw_manifest = _get(f"{release}/manifest.json")
    files = json.loads(raw_manifest)["files"]
    fetched = {"manifest.json": raw_manifest}
    for key, name in (("hashBin", "idx.bin"), ("hashMeta", "idx.json")):
        data = _get(f"{release}/{files[key]['path']}")
        if len(data) != files[key]["bytes"] or hashlib.sha256(data).hexdigest() != files[key]["sha256"]:
            raise ValueError(f"{name} does not match the release's manifest")
        fetched[name] = data
    out.mkdir(parents=True, exist_ok=True)
    for name, data in fetched.items():
        (out / name).write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy a release's art index into index/")
    parser.add_argument("release", help="URL of the release folder")
    parser.add_argument("--out", default=str(art_hash.DEFAULT_INDEX.parent), help="Output folder")
    args = parser.parse_args()
    fetch(args.release, Path(args.out))
    print(f"art index -> {args.out}  (from {args.release})")


if __name__ == "__main__":
    main()
