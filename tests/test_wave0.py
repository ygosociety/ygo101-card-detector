# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Boundary fixes (docs/BOUNDARIES.md DET-1, DET-2, DET-3, video.py):

- DET-1: the service is internal. No CORS headers; with DETECTOR_INTERNAL_SECRET
  set, requests without the right X-Internal-Secret are refused before their
  body is read (only /health stays open); oversize declared bodies get 413
  before buffering.
- DET-2: card_id is the catalogue card id (alternate arts mapped back to their
  card), image_id is the matched art.
- DET-3: confidence is 0-100 and the detector decides `resolved` with its own
  floor (min_conf, on the 0-100 scale).
- video.py and the other local modules api/detector import ship with the package.
"""
from __future__ import annotations

import ast
import json
import re
import tomllib
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import card_ids
import detector

ROOT = Path(__file__).resolve().parent.parent
SECRET = "s3cret-for-tests"


# ── fixtures ──────────────────────────────────────────────────────────────────

class _FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def setex(self, key: str, _ttl: int, value: str) -> None:
        self.data[key] = value

    def get(self, key: str) -> str | None:
        return self.data.get(key)


class _Queue:
    def __init__(self) -> None:
        self.queued: list[tuple[Callable[..., None], tuple[object, ...]]] = []

    def submit(self, fn: Callable[..., None], *args: object) -> None:
        self.queued.append((fn, args))

    def run_all(self) -> None:
        while self.queued:
            fn, args = self.queued.pop(0)
            fn(*args)


@pytest.fixture()
def jobs(monkeypatch: pytest.MonkeyPatch) -> _Queue:
    q = _Queue()
    monkeypatch.setattr(api, "_jobs", q)
    return q


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, jobs: _Queue) -> TestClient:
    monkeypatch.setattr(api, "rdb", _FakeRedis())
    monkeypatch.setattr(api.stats, "record", lambda *_a, **_kw: None)
    return TestClient(api.app)


@pytest.fixture()
def secured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_INTERNAL_SECRET", SECRET)


def _png() -> bytes:
    ok, buf = cv2.imencode(".png", np.full((8, 8, 3), 128, np.uint8))
    assert ok
    return buf.tobytes()


def _card(name: str, conf: float, card_id: int | None, image_id: int | None) -> detector.Card:
    return {"name": name, "card_id": card_id, "image_id": image_id, "conf": conf,
            "top_k": [{"name": name, "conf": conf}], "box": 1, "crop": np.zeros((2, 2, 3), np.uint8)}


# ── DET-1: internal-only ──────────────────────────────────────────────────────

def test_no_cors_headers_even_for_a_browser_origin(client: TestClient) -> None:
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers
    pre = client.options("/detect", headers={"Origin": "https://evil.example",
                                             "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in pre.headers


def test_without_a_configured_secret_requests_pass(client: TestClient) -> None:
    # Transition: until the secret is set on the detector, the API need not send it.
    assert client.get("/jobs/none").status_code == 404


@pytest.mark.parametrize("path, method", [
    ("/detect", "post"), ("/detect/async", "post"), ("/detect/youtube", "post"),
    ("/jobs/abc", "get"), ("/admin/stats", "get"), ("/openapi.json", "get"), ("/docs", "get"),
])
@pytest.mark.parametrize("header", [None, "wrong", SECRET + "x", ""])
def test_unsigned_or_wrongly_signed_request_is_401(client: TestClient, secured: None,
                                                   path: str, method: str, header: str | None) -> None:
    headers = {} if header is None else {"X-Internal-Secret": header}
    r = client.request(method.upper(), path, headers=headers)
    assert r.status_code == 401
    assert r.json() == {"detail": "Unauthorized"}
    assert SECRET not in r.text


def test_unsigned_upload_is_refused_before_the_body_is_read(secured: None) -> None:
    """The guard answers 401 without ever calling receive() (nothing buffered)."""
    import asyncio

    sent: list[dict[str, object]] = []
    received = 0

    async def receive() -> dict[str, object]:
        nonlocal received
        received += 1
        return {"type": "http.request", "body": b"x" * 1024, "more_body": True}

    async def send(msg: dict[str, object]) -> None:
        sent.append(msg)

    async def app(_scope: object, _receive: object, _send: object) -> None:
        raise AssertionError("the app must not run for an unsigned request")

    scope = {"type": "http", "method": "POST", "path": "/detect",
             "headers": [(b"content-type", b"multipart/form-data; boundary=x"),
                         (b"content-length", b"999999")]}
    asyncio.run(api.InternalGuard(app)(scope, receive, send))
    assert received == 0
    assert sent[0]["status"] == 401


def test_signed_request_passes(client: TestClient, secured: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": []})
    r = client.post("/detect", files={"file": ("a.png", _png(), "image/png")},
                    headers={"X-Internal-Secret": SECRET})
    assert r.status_code == 200


def test_previous_secret_is_accepted_during_rotation(client: TestClient, secured: None,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTOR_INTERNAL_SECRET_PREVIOUS", "old-secret")
    assert client.get("/jobs/x", headers={"X-Internal-Secret": "old-secret"}).status_code == 404
    assert client.get("/jobs/x", headers={"X-Internal-Secret": SECRET}).status_code == 404
    assert client.get("/jobs/x", headers={"X-Internal-Secret": "older"}).status_code == 401


def test_health_stays_open_for_the_container_healthcheck(client: TestClient, secured: None) -> None:
    assert client.get("/health").status_code == 200


def test_oversize_declared_body_is_413_before_buffering(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr(api, "MAX_BODY_BYTES", 100)
    sent: list[dict[str, object]] = []
    received = 0

    async def receive() -> dict[str, object]:
        nonlocal received
        received += 1
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg: dict[str, object]) -> None:
        sent.append(msg)

    async def app(_scope: object, _receive: object, _send: object) -> None:
        raise AssertionError("the app must not run for an oversize body")

    scope = {"type": "http", "method": "POST", "path": "/detect", "headers": [(b"content-length", b"101")]}
    asyncio.run(api.InternalGuard(app)(scope, receive, send))
    assert received == 0
    assert sent[0]["status"] == 413


def test_oversize_body_end_to_end(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_BODY_BYTES", 64)
    r = client.post("/detect", files={"file": ("a.png", b"x" * 200, "image/png")})
    assert r.status_code == 413


def _multipart(data: bytes, boundary: str = "b0undary") -> tuple[bytes, str]:
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def test_streamed_oversize_body_is_cut_off_with_413(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """No Content-Length (chunked): the guard stops reading once the body passes the cap."""
    import asyncio

    monkeypatch.setattr(api, "MAX_BODY_BYTES", 1000)
    body, ctype = _multipart(b"x" * 10_000)
    chunks = [body[i:i + 100] for i in range(0, len(body), 100)]
    received = 0
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        nonlocal received
        chunk = chunks[received]
        received += 1
        return {"type": "http.request", "body": chunk, "more_body": received < len(chunks)}

    async def send(msg: dict[str, object]) -> None:
        sent.append(msg)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/detect", "raw_path": b"/detect", "query_string": b"",
             "root_path": "", "server": ("test", 80), "client": ("test", 1),
             "headers": [(b"content-type", ctype.encode()), (b"transfer-encoding", b"chunked")]}
    asyncio.run(api.app(scope, receive, send))  # type: ignore[arg-type]
    assert sent[0]["status"] == 413
    assert received <= 1000 // 100 + 1  # stopped right after the cap, not at the end of the body
    # and end to end through the test client (chunked request, no Content-Length)
    r = client.post("/detect", content=iter(chunks), headers={"Content-Type": ctype})
    assert r.status_code == 413


def test_streamed_body_under_the_cap_passes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": []})
    body, ctype = _multipart(_png())

    def stream():  # type: ignore[no-untyped-def]
        yield body[:10]
        yield body[10:]

    r = client.post("/detect", content=stream(), headers={"Content-Type": ctype})
    assert r.status_code == 200


def test_streamed_oversize_json_body_is_413(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_BODY_BYTES", 50)

    def stream():  # type: ignore[no-untyped-def]
        yield b'{"url": "https://www.youtube.com/watch?v=' + b"a" * 200 + b'"}'

    r = client.post("/detect/youtube", content=stream(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_bad_content_length_is_400() -> None:
    import asyncio

    sent: list[dict[str, object]] = []

    async def send(msg: dict[str, object]) -> None:
        sent.append(msg)

    async def app(*_a: object) -> None:
        raise AssertionError("not reached")

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b""}

    scope = {"type": "http", "method": "POST", "path": "/detect", "headers": [(b"content-length", b"abc")]}
    asyncio.run(api.InternalGuard(app)(scope, receive, send))
    assert sent[0]["status"] == 400


def test_dockerfile_healthcheck_targets_the_open_path() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()
    for url in re.findall(r"http://localhost:8001(/[\w/]*)", dockerfile):
        assert url in api.OPEN_PATHS


# ── DET-2: catalogue card ids ─────────────────────────────────────────────────

CATALOGUE = [
    {"id": 46986414, "name": "Dark Magician",
     "card_images": [{"id": 46986414}, {"id": 36996508}, {"id": 46986415}]},
    {"id": 89631139, "name": "Blue-Eyes White Dragon", "card_images": [{"id": 89631139}, {"id": 89631141}]},
    {"id": 55144522, "name": "Pot of Greed"},  # no card_images
]


def test_build_maps_every_art_to_its_card() -> None:
    m = card_ids.build(CATALOGUE)
    assert m == {46986414: 46986414, 36996508: 46986414, 46986415: 46986414,
                 89631139: 89631139, 89631141: 89631139, 55144522: 55144522}


def test_id_map_resolution_rules() -> None:
    m = card_ids.IdMap(card_ids.build(CATALOGUE))
    assert m.card_id(36996508) == 46986414      # alternate art -> its card
    assert m.card_id(89631139) == 89631139      # primary art
    assert m.card_id(None) is None
    assert m.card_id(12345678) is None          # not a catalogue card at all
    legacy = card_ids.IdMap()
    assert legacy.card_id(36996508) == 36996508  # no map: old behaviour (image id)


def test_id_map_save_load_round_trip(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "id_map.json"
    card_ids.save(card_ids.build(CATALOGUE), p)
    assert json.loads(p.read_text())["36996508"] == 46986414
    assert card_ids.load(p).card_id(36996508) == 46986414


def test_id_map_load_is_lenient(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(card_ids.load(tmp_path / "missing.json")) == 0
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert len(card_ids.load(bad)) == 0
    arr = tmp_path / "arr.json"
    arr.write_text("[1, 2]")
    assert len(card_ids.load(arr)) == 0
    env = tmp_path / "env.json"
    card_ids.save({1: 2}, env)
    monkeypatch.setenv(card_ids.ID_MAP_ENV, str(env))
    assert card_ids.load().card_id(1) == 2


def test_resolve_label_returns_card_and_image_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "_id_map", card_ids.IdMap(card_ids.build(CATALOGUE)))
    assert detector.resolve_label("Dark-Magician-36996508") == ("Dark Magician", 46986414, 36996508)
    assert detector.resolve_label("Dark-Magician") == ("Dark Magician", None, None)
    assert detector.info()["id_map_entries"] == 6


def test_alt_art_scan_returns_the_card_id_and_the_image_id(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through classify_crops' label resolution and the /detect response."""
    monkeypatch.setattr(detector, "_id_map", card_ids.IdMap(card_ids.build(CATALOGUE)))
    name, card_id, image_id = detector.resolve_label("Dark-Magician-36996508")
    monkeypatch.setattr(detector, "detect",
                        lambda bgr: {"image": None, "cards": [_card(name, 90.0, card_id, image_id)]})
    r = client.post("/detect", files={"file": ("a.png", _png(), "image/png")})
    card = r.json()["cards"][0]
    assert (card["card_id"], card["image_id"], card["resolved"]) == (46986414, 36996508, True)


def test_build_index_writes_the_id_map_next_to_the_index() -> None:
    src = (ROOT / "build_index.py").read_text()
    assert 'card_ids.save(id_map, INDEX_DIR / "id_map.json")' in src
    assert card_ids.DEFAULT_ID_MAP == ROOT / "index" / "id_map.json"


# ── DET-3: confidence scale and `resolved` ────────────────────────────────────

@pytest.mark.parametrize("card_id, conf, min_conf, expected", [
    (1, 15.0, 15.0, True),
    (1, 14.99, 15.0, False),
    (1, 0.6, 0.5, True),     # a 0-1 floor on the 0-100 scale is (almost) no floor
    (1, 60.0, 50.0, True),
    (1, 40.0, 50.0, False),
    (None, 99.0, 15.0, False),
    (0, 99.0, 15.0, False),
])
def test_is_resolved(card_id: int | None, conf: float, min_conf: float, expected: bool) -> None:
    assert detector.is_resolved(card_id, conf, min_conf) is expected


def test_detect_marks_resolved_with_the_default_floor(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "MIN_RESOLVE_CONF", 15.0)
    cards = [_card("Hi", 80.0, 1, 1), _card("Low", 5.0, 2, 2), _card("NoId", 99.0, None, None)]
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": cards})
    r = client.post("/detect", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    assert [(c["name"], c["resolved"]) for c in r.json()["cards"]] == [("Hi", True), ("Low", False), ("NoId", False)]


def test_detect_min_conf_query_is_on_the_0_100_scale(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    cards = [_card("A", 60.0, 1, 1), _card("B", 40.0, 2, 2)]
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": cards})
    r = client.post("/detect?min_conf=50", files={"file": ("a.png", _png(), "image/png")})
    assert [c["resolved"] for c in r.json()["cards"]] == [True, False]
    assert client.post("/detect?min_conf=101", files={"file": ("a.png", _png(), "image/png")}).status_code == 422
    assert client.post("/detect?min_conf=-1", files={"file": ("a.png", _png(), "image/png")}).status_code == 422


def test_async_job_applies_min_conf(client: TestClient, jobs: _Queue, monkeypatch: pytest.MonkeyPatch) -> None:
    cards = [_card("A", 60.0, 1, 1), _card("B", 40.0, 2, 2)]
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": cards})
    r = client.post("/detect/async?min_conf=50", files={"file": ("a.png", _png(), "image/png")})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert [c["resolved"] for c in job["cards"]] == [True, False]


def test_youtube_request_min_conf_is_bounded(client: TestClient) -> None:
    url = "https://www.youtube.com/watch?v=abc"
    assert client.post("/detect/youtube", json={"url": url, "min_conf": 150}).status_code == 422
    assert client.post("/detect/youtube", json={"url": url, "min_conf": 50}).status_code == 202


def test_old_jobs_without_the_new_fields_still_validate(client: TestClient) -> None:
    """Jobs written by the previous release (no image_id / resolved) still poll fine."""
    api.rdb.setex(api._job_key("old"), 60, json.dumps({
        "status": "done", "progress": 1.0, "error": None,
        "cards": [{"name": "X", "card_id": 1, "conf": 50.0, "top_k": [], "section": None}],
    }))
    card = client.get("/jobs/old").json()["cards"][0]
    assert card["image_id"] is None and card["resolved"] is False


def test_openapi_documents_the_contract(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    props = schema["components"]["schemas"]["CardResult"]["properties"]
    assert {"card_id", "image_id", "conf", "resolved"} <= set(props)
    params = {p["name"] for p in schema["paths"]["/detect"]["post"].get("parameters", [])}
    assert "min_conf" in params
    assert "section" not in props  # deck sections are the client's call (from the corners)


def test_api_version_matches_the_package(client: TestClient) -> None:
    project = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text())["project"]
    assert client.get("/openapi.json").json()["info"]["version"] == project["version"]


# ── video.py (and every local module) ships ───────────────────────────────────

def _local_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return {n for n in names if (ROOT / f"{n}.py").exists()}


def test_runtime_modules_are_packaged_and_not_ignored() -> None:
    py_modules = set(tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["py-modules"])
    runtime: set[str] = {"api"}
    frontier = ["api"]
    while frontier:
        for dep in _local_imports(ROOT / f"{frontier.pop()}.py") - runtime:
            runtime.add(dep)
            frontier.append(dep)
    assert {"detector", "stats", "video", "card_ids"} <= runtime
    assert runtime <= py_modules, f"missing from py-modules: {runtime - py_modules}"
    ignored = [ln.strip() for f in (".gitignore", ".dockerignore") for ln in (ROOT / f).read_text().splitlines()]
    for mod in runtime:
        assert f"{mod}.py" not in ignored
