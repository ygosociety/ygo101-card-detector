# SPDX-License-Identifier: AGPL-3.0-or-later
"""
The detector on real ygo101 deck exports (bench/), at full size and half size. Needs the
HichTala/draw2 models in the local Hugging Face cache and is skipped without them (CI has none):

    YGO_BENCH=1 python -m pytest tests/test_bench_regression.py

Floors are a little under the 2026-11-20 results (bench/results.json): full size top-1 / recall
95.6%, half size recall 73.7%.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.getenv("YGO_BENCH") != "1", reason="set YGO_BENCH=1 (needs the cached models)")

BENCH = Path(__file__).resolve().parent.parent / "bench"


@pytest.fixture(scope="module")
def bench_module():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, str(BENCH))
    import bench  # noqa: E402
    import detector

    detector.load()
    return bench


def _run(bench_module, scale: float) -> dict:
    import json

    decks = json.loads((BENCH / "decks.json").read_text())
    return bench_module.run(decks, scale)["summary"]


def test_full_size_exports(bench_module):
    s = _run(bench_module, 1.0)
    assert s["top1"] >= 0.94
    assert s["recall"] >= 0.94


def test_half_size_exports(bench_module):
    s = _run(bench_module, 0.5)
    assert s["top1"] >= 0.90
    assert s["recall"] >= 0.70
