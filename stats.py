# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Request / outcome metrics for the admin dashboard, kept in Redis so they
survive restarts and are shared across workers.

Outcomes per endpoint:
  ok        — handled (cards may be 0: counted separately as `empty`)
  rejected  — the caller's fault (not an image, too big, bad URL): 4xx
  failed    — our fault (exception, undecodable frame, download failed)

Keys (prefix detector:stats):
  :totals            hash  "<endpoint>:<field>" -> int, since the first request
  :day:<YYYY-MM-DD>  hash  same fields, per UTC day, kept 40 days
  :lat:<endpoint>    list  last 500 durations in ms (newest first)
  :errors            list  last 50 failures as JSON (newest first)
  :since             str   ISO time of the first recorded request
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from redis import Redis

log = logging.getLogger("ygo-detector.stats")

PREFIX = "detector:stats"
ENDPOINTS = ("detect", "detect_async", "youtube")
OUTCOMES = ("ok", "rejected", "failed")
DAY_TTL = 40 * 86400
LATENCY_KEEP = 500
ERRORS_KEEP = 50


def _day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime("%Y-%m-%d")


def record(rdb: Redis, endpoint: str, outcome: str, ms: float | None = None, cards: int | None = None,
           error: str | None = None, status: int | None = None) -> None:
    """Best effort: metrics must never break a detection request."""
    try:
        day_key = f"{PREFIX}:day:{_day()}"
        p = rdb.pipeline()
        p.setnx(f"{PREFIX}:since", datetime.now(timezone.utc).isoformat())
        for key in (f"{PREFIX}:totals", day_key):
            p.hincrby(key, f"{endpoint}:{outcome}", 1)
            if cards is not None:
                p.hincrby(key, f"{endpoint}:cards", int(cards))
                if cards == 0 and outcome == "ok":
                    p.hincrby(key, f"{endpoint}:empty", 1)
        p.expire(day_key, DAY_TTL)
        if ms is not None:
            p.lpush(f"{PREFIX}:lat:{endpoint}", int(ms))
            p.ltrim(f"{PREFIX}:lat:{endpoint}", 0, LATENCY_KEEP - 1)
        if outcome == "failed" and error:
            p.lpush(f"{PREFIX}:errors", json.dumps({
                "at": datetime.now(timezone.utc).isoformat(),
                "endpoint": endpoint,
                "status": status,
                "error": str(error)[:300],
            }))
            p.ltrim(f"{PREFIX}:errors", 0, ERRORS_KEEP - 1)
        p.execute()
    except Exception as e:  # Redis down etc.: log and carry on
        log.warning(f"[stats] could not record {endpoint}/{outcome}: {e}")


def _percentile(sorted_vals: list[int], q: float) -> int | None:
    if not sorted_vals:
        return None
    i = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[i]


def _endpoint_block(h: Mapping[str, str | int], endpoint: str) -> dict[str, int]:
    def get(field: str) -> int:
        return int(h.get(f"{endpoint}:{field}", 0))
    return {o: get(o) for o in OUTCOMES} | {"cards": get("cards"), "empty": get("empty")}


def _parse_errors(raws: list[str]) -> list[dict[str, object]]:
    errors = []
    for raw in raws:
        try:
            errors.append(json.loads(raw))
        except (TypeError, ValueError) as e:
            log.warning(f"[stats] skipping unreadable entry in {PREFIX}:errors ({e}): {str(raw)[:80]!r}")
    return errors


def summary(rdb: Redis, days: int = 14) -> dict[str, object]:
    # One round-trip for everything: totals, per-endpoint latencies, the day
    # hashes and the error list (this used to be ~18 sequential calls).
    today = datetime.now(timezone.utc).date()
    dates = [(today - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days - 1, -1, -1)]
    p = rdb.pipeline()
    p.hgetall(f"{PREFIX}:totals")
    for ep in ENDPOINTS:
        p.lrange(f"{PREFIX}:lat:{ep}", 0, -1)
    for d in dates:
        p.hgetall(f"{PREFIX}:day:{d}")
    p.lrange(f"{PREFIX}:errors", 0, ERRORS_KEEP - 1)
    p.get(f"{PREFIX}:since")
    res = p.execute()
    totals, lats = res[0] or {}, res[1:1 + len(ENDPOINTS)]
    day_hashes = res[1 + len(ENDPOINTS):1 + len(ENDPOINTS) + len(dates)]
    raw_errors, since = res[-2], res[-1]

    endpoints: dict[str, dict[str, object]] = {}
    for ep, raw_lat in zip(ENDPOINTS, lats):
        block: dict[str, object] = dict(_endpoint_block(totals, ep))
        lat = sorted(int(x) for x in (raw_lat or []))
        block["latencyMs"] = {
            "samples": len(lat),
            "avg": round(sum(lat) / len(lat)) if lat else None,
            "p50": _percentile(lat, 0.5),
            "p95": _percentile(lat, 0.95),
        }
        endpoints[ep] = block

    daily: list[dict[str, str | int]] = []
    for d, raw_h in zip(dates, day_hashes):
        h = raw_h or {}
        row: dict[str, str | int] = {"date": d}
        for o in OUTCOMES:
            row[o] = sum(int(h.get(f"{ep}:{o}", 0)) for ep in ENDPOINTS)
        daily.append(row)

    errors = _parse_errors(raw_errors or [])
    return {"since": since, "endpoints": endpoints, "daily": daily, "recentErrors": errors}
