# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import pytest

import card_ids
import detector


@pytest.fixture(autouse=True)
def _hermetic_detector_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test reads a local index/id_map.json or a developer's internal secret."""
    monkeypatch.setattr(detector, "_id_map", card_ids.IdMap())
    monkeypatch.delenv("DETECTOR_INTERNAL_SECRET", raising=False)
    monkeypatch.delenv("DETECTOR_INTERNAL_SECRET_PREVIOUS", raising=False)
