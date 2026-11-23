# SPDX-License-Identifier: AGPL-3.0-or-later
"""
The detector on real ygo101 deck exports (bench/), at full size and half size. Needs the
HichTala/draw2 models in the local Hugging Face cache and is skipped without them (CI has none):

    YGO_BENCH=1 python -m pytest tests/test_bench_regression.py

Floors are a little under the 2026-11-23 results on the 16 exports (bench/results.json "after"):
full size top-1 89.7% / recall 89.2%, three-quarter size recall 86.1%, half size recall 69.4%,
precision 99.2% or more at every size. Some cards of the newer decks are not in the classifier
at all, which caps recall under 100% even at full size.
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
    assert s["top1"] >= 0.88
    assert s["recall"] >= 0.88
    assert s["precision"] >= 0.99


def test_three_quarter_size_exports(bench_module):
    # where the crop retry adds the most (83.6% recall without it)
    s = _run(bench_module, 0.75)
    assert s["recall"] >= 0.85
    assert s["precision"] >= 0.99


def test_half_size_exports(bench_module):
    s = _run(bench_module, 0.5)
    assert s["top1"] >= 0.85
    assert s["recall"] >= 0.68
    assert s["precision"] >= 0.98
