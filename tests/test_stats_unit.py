# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for stats.py against an in-memory Redis stand-in (no server needed).

FakeRedis implements only the commands stats.py uses, with decode_responses=True
semantics (everything comes back as str). Pipelines queue calls and run them on
execute(), like redis-py, and count round-trips so the summary batching is checked.
"""
import json
import logging
from datetime import datetime, timedelta, timezone

import pytest

import stats


class FakeRedis:
    def __init__(self):
        self.hashes: dict[str, dict[str, str]] = {}
        self.lists: dict[str, list[str]] = {}
        self.strings: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.round_trips = 0

    # -- commands -----------------------------------------------------------
    def setnx(self, key, value):
        if key in self.strings:
            return False
        self.strings[key] = str(value)
        return True

    def get(self, key):
        return self.strings.get(key)

    def hincrby(self, key, field, amount=1):
        h = self.hashes.setdefault(key, {})
        h[field] = str(int(h.get(field, 0)) + int(amount))
        return int(h[field])

    def hget(self, key, field):
        return self.hashes.get(key, {}).get(field)

    def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    def expire(self, key, seconds):
        self.ttls[key] = int(seconds)
        return True

    def lpush(self, key, *values):
        lst = self.lists.setdefault(key, [])
        for v in values:
            lst.insert(0, str(v))
        return len(lst)

    def ltrim(self, key, start, end):
        lst = self.lists.get(key, [])
        self.lists[key] = lst[start:] if end == -1 else lst[start:end + 1]
        return True

    def lrange(self, key, start, end):
        lst = self.lists.get(key, [])
        return lst[start:] if end == -1 else lst[start:end + 1]

    def pipeline(self):
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, rdb):
        self.rdb = rdb
        self.calls = []

    def __getattr__(self, name):
        def queue(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return self
        return queue

    def execute(self):
        self.rdb.round_trips += 1
        out = [getattr(self.rdb, n)(*a, **k) for n, a, k in self.calls]
        self.calls = []
        return out


class BrokenRedis:
    """Every command (and pipeline execute) raises, like a Redis that is down."""

    def pipeline(self):
        return BrokenPipeline()

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise ConnectionError("redis is down")
        return fail


class BrokenPipeline(FakePipeline):
    def __init__(self):
        super().__init__(None)

    def execute(self):
        raise ConnectionError("redis is down")


def today_key():
    return f"{stats.PREFIX}:day:{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"


@pytest.fixture()
def rdb():
    return FakeRedis()


def test_records_success_with_cards_latency_and_empty(rdb):
    stats.record(rdb, "detect", "ok", ms=120.7, cards=3)
    stats.record(rdb, "detect", "ok", ms=80, cards=0)
    totals = rdb.hgetall(f"{stats.PREFIX}:totals")
    assert totals == {"detect:ok": "2", "detect:cards": "3", "detect:empty": "1"}
    assert rdb.hgetall(today_key()) == totals
    assert rdb.lrange(f"{stats.PREFIX}:lat:detect", 0, -1) == ["80", "120"]
    assert rdb.get(f"{stats.PREFIX}:since")
    assert rdb.lrange(f"{stats.PREFIX}:errors", 0, -1) == []


def test_rejected_does_not_count_empty_or_errors(rdb):
    stats.record(rdb, "detect", "rejected", cards=0, error="not an image", status=400)
    assert rdb.hget(f"{stats.PREFIX}:totals", "detect:rejected") == "1"
    assert rdb.hget(f"{stats.PREFIX}:totals", "detect:empty") is None
    assert rdb.lrange(f"{stats.PREFIX}:errors", 0, -1) == []


def test_failed_records_error_entry(rdb):
    stats.record(rdb, "youtube", "failed", ms=5000, error="x" * 1000, status=502)
    assert rdb.hget(today_key(), "youtube:failed") == "1"
    (raw,) = rdb.lrange(f"{stats.PREFIX}:errors", 0, -1)
    entry = json.loads(raw)
    assert entry["endpoint"] == "youtube" and entry["status"] == 502
    assert entry["error"] == "x" * 300  # truncated
    assert entry["at"]


def test_since_is_set_once(rdb):
    stats.record(rdb, "detect", "ok")
    first = rdb.get(f"{stats.PREFIX}:since")
    stats.record(rdb, "detect", "ok")
    assert rdb.get(f"{stats.PREFIX}:since") == first


def test_day_hash_gets_ttl(rdb):
    stats.record(rdb, "detect_async", "ok", cards=1)
    assert rdb.ttls == {today_key(): stats.DAY_TTL}


def test_latency_list_is_capped(rdb):
    for i in range(stats.LATENCY_KEEP + 25):
        stats.record(rdb, "detect", "ok", ms=i)
    lat = rdb.lrange(f"{stats.PREFIX}:lat:detect", 0, -1)
    assert len(lat) == stats.LATENCY_KEEP
    assert lat[0] == str(stats.LATENCY_KEEP + 24)  # newest first


def test_error_list_is_capped(rdb):
    for i in range(stats.ERRORS_KEEP + 10):
        stats.record(rdb, "detect", "failed", error=f"boom {i}")
    errs = rdb.lrange(f"{stats.PREFIX}:errors", 0, -1)
    assert len(errs) == stats.ERRORS_KEEP
    assert json.loads(errs[0])["error"] == f"boom {stats.ERRORS_KEEP + 9}"


def test_summary_aggregates_endpoints_and_latency(rdb):
    stats.record(rdb, "detect", "ok", ms=120, cards=3)
    stats.record(rdb, "detect", "ok", ms=80, cards=0)
    stats.record(rdb, "detect", "rejected", status=400)
    stats.record(rdb, "youtube", "failed", ms=5000, error="Video too long")

    out = stats.summary(rdb, days=3)
    d = out["endpoints"]["detect"]
    assert {k: d[k] for k in ("ok", "rejected", "failed", "cards", "empty")} == {
        "ok": 2, "rejected": 1, "failed": 0, "cards": 3, "empty": 1}
    assert d["latencyMs"] == {"samples": 2, "avg": 100, "p50": 80, "p95": 120}
    assert out["endpoints"]["detect_async"]["latencyMs"] == {
        "samples": 0, "avg": None, "p50": None, "p95": None}
    assert out["recentErrors"][0]["error"] == "Video too long"
    assert out["since"] == rdb.get(f"{stats.PREFIX}:since")
    assert list(out) == ["since", "endpoints", "daily", "recentErrors"]


def test_summary_daily_rows_cover_requested_days_oldest_first(rdb):
    today = datetime.now(timezone.utc).date()
    two_ago = (today - timedelta(days=2)).strftime("%Y-%m-%d")
    rdb.hincrby(f"{stats.PREFIX}:day:{two_ago}", "detect:ok", 4)
    rdb.hincrby(f"{stats.PREFIX}:day:{two_ago}", "youtube:ok", 1)
    rdb.hincrby(f"{stats.PREFIX}:day:{two_ago}", "detect_async:failed", 2)
    stats.record(rdb, "detect", "rejected")

    daily = stats.summary(rdb, days=5)["daily"]
    assert [r["date"] for r in daily] == [
        (today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(4, -1, -1)]
    assert daily[2] == {"date": two_ago, "ok": 5, "rejected": 0, "failed": 2}
    assert daily[-1]["rejected"] == 1
    assert daily[0] == {"date": daily[0]["date"], "ok": 0, "rejected": 0, "failed": 0}


def test_summary_uses_a_single_round_trip(rdb):
    stats.record(rdb, "detect", "ok", ms=5, cards=1)
    rdb.round_trips = 0
    stats.summary(rdb, days=14)
    assert rdb.round_trips == 1


def test_summary_on_empty_redis(rdb):
    out = stats.summary(rdb, days=1)
    assert out["since"] is None
    assert out["recentErrors"] == []
    assert out["endpoints"]["youtube"]["ok"] == 0
    assert len(out["daily"]) == 1


def test_summary_skips_and_logs_unreadable_errors(rdb, caplog):
    rdb.lpush(f"{stats.PREFIX}:errors", json.dumps({"error": "good"}))
    rdb.lpush(f"{stats.PREFIX}:errors", "{not json")
    with caplog.at_level(logging.WARNING, logger="ygo-detector.stats"):
        out = stats.summary(rdb, days=1)
    assert out["recentErrors"] == [{"error": "good"}]
    assert "unreadable" in caplog.text


def test_record_never_raises_when_redis_is_down(caplog):
    with caplog.at_level(logging.WARNING, logger="ygo-detector.stats"):
        stats.record(BrokenRedis(), "detect", "failed", ms=1, cards=1, error="x", status=500)
    assert "could not record detect/failed" in caplog.text
