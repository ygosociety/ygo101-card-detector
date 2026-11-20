# SPDX-License-Identifier: AGPL-3.0-or-later
import os
import pytest
import redis

import stats

URL = os.getenv("STATS_TEST_REDIS_URL")


@pytest.fixture()
def rdb():
    if not URL:
        pytest.skip("set STATS_TEST_REDIS_URL to run against a scratch Redis")
    r = redis.from_url(URL, decode_responses=True)
    r.flushdb()
    yield r
    r.flushdb()


def test_counts_outcomes_cards_latency_and_errors(rdb):
    stats.record(rdb, "detect", "ok", ms=120, cards=3)
    stats.record(rdb, "detect", "ok", ms=80, cards=0)
    stats.record(rdb, "detect", "rejected", status=400)
    stats.record(rdb, "youtube", "failed", ms=5000, error="Video too long", status=None)

    out = stats.summary(rdb, days=3)
    d = out["endpoints"]["detect"]
    assert (d["ok"], d["rejected"], d["failed"], d["cards"], d["empty"]) == (2, 1, 0, 3, 1)
    assert d["latencyMs"] == {"samples": 2, "avg": 100, "p50": 80, "p95": 120}
    assert out["endpoints"]["youtube"]["failed"] == 1
    assert out["daily"][-1] == {"date": out["daily"][-1]["date"], "ok": 2, "rejected": 1, "failed": 1}
    assert len(out["daily"]) == 3
    assert out["recentErrors"][0]["error"] == "Video too long"
    assert out["since"]


def test_recording_never_raises_when_redis_is_down():
    broken = redis.from_url("redis://127.0.0.1:1", socket_connect_timeout=0.2)
    stats.record(broken, "detect", "ok", ms=1, cards=1)  # logs, does not raise
