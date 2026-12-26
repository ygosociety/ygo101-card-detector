# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Tests for api.py that need no Redis, no model weights and no network.

- Neuron export detection and grid slicing run on synthetic numpy band images
  (uniform rows = background, random-noise rows = card art).
- detector.detect / classify_crops are monkeypatched with fakes.
- The job store (api.rdb) is a dict-backed stand-in, stats.record is captured,
  and the job pool is replaced by a queue the test drains by hand, so the
  'pending' state can be observed before a job starts.
"""
from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api
import detector
import video

RNG_SEED = 0


# ── fakes ─────────────────────────────────────────────────────────────────────

class FakeRedis:
    """Only the two commands the job store uses (decode_responses=True semantics)."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.data[key] = value
        self.ttls[key] = ttl

    def get(self, key: str) -> str | None:
        return self.data.get(key)


class QueueExecutor:
    """Stands in for the job ThreadPoolExecutor: queues work until run_all()."""

    def __init__(self) -> None:
        self.queued: list[tuple[Callable[..., None], tuple[object, ...]]] = []

    def submit(self, fn: Callable[..., None], *args: object) -> None:
        self.queued.append((fn, args))

    def run_all(self) -> None:
        while self.queued:
            fn, args = self.queued.pop(0)
            fn(*args)


def fake_card(name: str, conf: float, card_id: int | None = None,
              image_id: int | None = None) -> detector.Card:
    return {
        "name": name,
        "card_id": card_id,
        "image_id": card_id if image_id is None else image_id,
        "conf": conf,
        "top_k": [{"name": name, "conf": conf}, {"name": "Other", "conf": 1.23456}],
        "box": 0,
        "crop": np.zeros((2, 2, 3), np.uint8),
    }


@pytest.fixture()
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, dict[str, object]]]:
    calls: list[tuple[str, str, dict[str, object]]] = []

    def record(_rdb: object, endpoint: str, outcome: str, **kw: object) -> None:
        calls.append((endpoint, outcome, kw))

    monkeypatch.setattr(api.stats, "record", record)
    return calls


@pytest.fixture()
def fake_rdb(monkeypatch: pytest.MonkeyPatch) -> FakeRedis:
    r = FakeRedis()
    monkeypatch.setattr(api, "rdb", r)
    return r


@pytest.fixture()
def jobs(monkeypatch: pytest.MonkeyPatch) -> QueueExecutor:
    q = QueueExecutor()
    monkeypatch.setattr(api, "_jobs", q)
    return q


@pytest.fixture()
def client(fake_rdb: FakeRedis, recorded: list[object], jobs: QueueExecutor) -> TestClient:
    # Not used as a context manager, so the startup hook (detector.load) never runs.
    return TestClient(api.app)


# ── synthetic images ──────────────────────────────────────────────────────────

def noise_rows(rng: np.random.Generator, n: int, w: int) -> np.ndarray:
    return rng.integers(0, 256, size=(n, w, 3), dtype=np.uint8)


def flat_rows(n: int, w: int, value: int) -> np.ndarray:
    return np.full((n, w, 3), value, np.uint8)


def neuron_export(w: int = 500) -> np.ndarray:
    """
    1000 px tall: dark header (rows 0-99), then four rows of card art, each one card tall
    (101 px for 50 px wide cards, about a card's aspect). Main rows 1 and 2 are 9 px apart
    (one section, two rows), then 289 and 99 px gaps split off the extra and side sections.
    """
    rng = np.random.default_rng(RNG_SEED)
    parts = [
        flat_rows(100, w, 20),          # header + top margin
        noise_rows(rng, 101, w),        # main row 1: 100-200
        flat_rows(9, w, 60),
        noise_rows(rng, 101, w),        # main row 2: 210-310
        flat_rows(289, w, 60),
        noise_rows(rng, 101, w),        # extra: 600-700
        flat_rows(99, w, 60),
        noise_rows(rng, 101, w),        # side: 800-900
        flat_rows(99, w, 60),
    ]
    img = np.concatenate(parts, axis=0)
    assert img.shape[0] == 1000
    return img


def png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


# ── Neuron section detection ──────────────────────────────────────────────────

def test_neuron_export_splits_into_main_extra_side() -> None:
    sections = api._detect_neuron_sections(neuron_export())
    assert sections is not None
    assert [s["band"] for s in sections] == [0, 1, 2]
    # card width 50 px -> upscaled x3 to reach ~150 px per card
    main, extra, side = (s["img"] for s in sections)
    assert main.shape == ((310 - 100 + 1) * 3, 1500, 3)
    assert extra.shape == ((700 - 600 + 1) * 3, 1500, 3)
    assert side.shape == ((900 - 800 + 1) * 3, 1500, 3)


def test_up_to_three_bands_are_each_a_section() -> None:
    rng = np.random.default_rng(RNG_SEED)
    w = 400
    img = np.concatenate([
        flat_rows(100, w, 10),
        noise_rows(rng, 200, w),
        flat_rows(100, w, 60),
        noise_rows(rng, 100, w),
        flat_rows(100, w, 60),
    ])
    sections = api._detect_neuron_sections(img)
    assert sections is not None
    assert [s["band"] for s in sections] == [0, 1]


def test_bright_header_is_not_a_neuron_export() -> None:
    img = neuron_export()
    img[:100] = 200
    assert api._detect_neuron_sections(img) is None


def test_dark_image_without_card_art_is_not_a_neuron_export() -> None:
    assert api._detect_neuron_sections(flat_rows(600, 300, 15)) is None


def test_bands_shorter_than_min_height_are_ignored() -> None:
    rng = np.random.default_rng(RNG_SEED)
    w = 300
    # MIN_HEIGHT is 4% of 1000 = 40 rows; a 30-row band does not count
    img = np.concatenate([flat_rows(100, w, 10), noise_rows(rng, 30, w), flat_rows(870, w, 60)])
    assert api._detect_neuron_sections(img) is None


# ── Neuron grid slicing ───────────────────────────────────────────────────────

def test_slice_section_into_ten_cards_per_row() -> None:
    rng = np.random.default_rng(RNG_SEED)
    w = 1005
    section = np.concatenate([
        flat_rows(20, w, 60),
        noise_rows(rng, 111, w),   # row 20-130
        flat_rows(29, w, 60),
        noise_rows(rng, 121, w),   # row 160-280
        flat_rows(19, w, 60),
    ])
    crops = api._slice_neuron_section(section)
    assert len(crops) == 20
    assert {c.shape[0] for c in crops[:10]} == {111}
    assert {c.shape[0] for c in crops[10:]} == {121}
    # equal columns, the last one takes the remainder
    assert [c.shape[1] for c in crops[:10]] == [100] * 9 + [105]


def test_slice_section_custom_cards_per_row_and_open_ended_band() -> None:
    rng = np.random.default_rng(RNG_SEED)
    w = 300
    section = np.concatenate([flat_rows(10, w, 60), noise_rows(rng, 90, w)])  # band runs to the bottom
    crops = api._slice_neuron_section(section, cards_per_row=3)
    assert len(crops) == 3
    assert all(c.shape == (90, 100, 3) for c in crops)


def test_slice_blank_section_has_no_crops() -> None:
    assert api._slice_neuron_section(flat_rows(200, 500, 60)) == []


# ── response building ─────────────────────────────────────────────────────────

def test_card_to_dict_rounds_and_drops_internal_fields() -> None:
    out = api._card_to_dict(fake_card("Dark Magician", 87.6543, 46986414))
    assert out == {
        "name": "Dark Magician",
        "card_id": 46986414,
        "image_id": 46986414,
        "conf": 87.65,
        "resolved": True,
        "top_k": [{"name": "Dark Magician", "conf": 87.65}, {"name": "Other", "conf": 1.23}],
    }
    json.dumps(out)  # no numpy arrays left


def test_card_to_dict_without_card_id_or_corners() -> None:
    out = api._card_to_dict(fake_card("Kuriboh", 50.0))
    assert out["card_id"] is None and "section" not in out
    assert "corners" not in out


def test_card_to_dict_rounds_the_cards_corners_and_a_video_drops_them() -> None:
    card = {**fake_card("Kuriboh", 50.0), "corners": [(1.04, 2.06), (3.0, 2.0), (3.0, 9.99), (1.0, 9.9)]}
    assert api._card_to_dict(card)["corners"] == [(1.0, 2.1), (3.0, 2.0), (3.0, 10.0), (1.0, 9.9)]
    assert api._card_to_dict(card, corners=[(5.0, 6.0)] * 4)["corners"] == [(5.0, 6.0)] * 4
    assert "corners" not in api._card_to_dict(card, corners=[])
    assert "corners" not in api._sorted_cards({"Kuriboh": card})[0]  # type: ignore[dict-item]


# ── /health, /admin/stats, /jobs ──────────────────────────────────────────────

def test_health_reports_classifier_without_loading_models(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", **detector.info()}
    assert set(r.json()) == {"status", "classifier", "models_loaded", "id_map_entries", "art_index_entries"}


def test_admin_stats_adds_model_info(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api.stats, "summary", lambda _rdb: {"endpoints": {}})
    r = client.get("/admin/stats")
    assert r.status_code == 200
    assert r.json() == {"endpoints": {}, "model": detector.info()}


def test_unknown_job_is_404(client: TestClient) -> None:
    assert client.get("/jobs/nope").status_code == 404


# ── /detect ───────────────────────────────────────────────────────────────────

def test_detect_returns_cards(client: TestClient, recorded: list[tuple[str, str, dict[str, object]]],
                              monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[np.ndarray] = []

    threads: list[str] = []

    def fake_detect(bgr: np.ndarray) -> dict[str, object]:
        seen.append(bgr)
        threads.append(threading.current_thread().name)
        return {"image": None, "cards": [fake_card("Blue-Eyes White Dragon", 91.237, 89631139)]}

    monkeypatch.setattr(detector, "detect", fake_detect)
    img = np.full((40, 30, 3), 128, np.uint8)
    r = client.post("/detect", files={"file": ("a.png", png(img), "image/png")})
    assert r.status_code == 200
    assert r.json() == {
        "classifier": detector.info()["classifier"],
        "cards": [{
            "name": "Blue-Eyes White Dragon",
            "card_id": 89631139,
            "image_id": 89631139,
            "conf": 91.24,
            "resolved": True,
            "top_k": [{"name": "Blue-Eyes White Dragon", "conf": 91.24}, {"name": "Other", "conf": 1.23}],
            "corners": None,
        }],
    }
    assert seen[0].shape == (40, 30, 3)
    assert threads[0].startswith("AnyIO worker thread")  # inference ran off the event loop
    assert recorded[-1][:2] == ("detect", "ok") and recorded[-1][2]["cards"] == 1


def test_detect_does_not_grid_slice_neuron_exports(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": []})

    def no_slicing(*_a: object, **_kw: object) -> list[object]:
        raise AssertionError("sync /detect must not use the Neuron path")

    monkeypatch.setattr(detector, "classify_crops", no_slicing)
    r = client.post("/detect", files={"file": ("n.png", png(neuron_export()), "image/png")})
    assert r.status_code == 200
    assert r.json()["cards"] == []


def test_detect_rejects_non_image(client: TestClient, recorded: list[tuple[str, str, dict[str, object]]]) -> None:
    r = client.post("/detect", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert r.json()["detail"] == "File must be an image"
    assert recorded[-1][:2] == ("detect", "rejected") and recorded[-1][2]["status"] == 400


def test_detect_rejects_oversized_upload(client: TestClient, recorded: list[tuple[str, str, dict[str, object]]],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 16)
    r = client.post("/detect", files={"file": ("a.png", b"x" * 17, "image/png")})
    assert r.status_code == 413
    assert recorded[-1][:2] == ("detect", "rejected") and recorded[-1][2]["status"] == 413


@pytest.mark.parametrize("endpoint", ["detect", "detect/async"])
def test_a_picture_with_too_many_pixels_is_refused_before_decoding(
        endpoint: str, client: TestClient, jobs: QueueExecutor,
        recorded: list[tuple[str, str, dict[str, object]]], monkeypatch: pytest.MonkeyPatch) -> None:
    def no_decoding(_data: bytes) -> None:
        raise AssertionError("must not be decoded")

    monkeypatch.setattr(api, "_decode", no_decoding)
    monkeypatch.setattr(api, "MAX_IMAGE_PIXELS", 99)
    r = client.post(f"/{endpoint}", files={"file": ("a.png", png(np.zeros((10, 10, 3), np.uint8)), "image/png")})
    assert r.status_code == 413
    assert r.json()["detail"] == "Image too large (max 50 megapixels). Please send a smaller one."
    assert recorded[-1][1] == "rejected" and recorded[-1][2]["status"] == 413


def test_the_pixel_limit_reads_the_header_only(monkeypatch: pytest.MonkeyPatch) -> None:
    for ext in (".png", ".jpg", ".webp", ".bmp"):
        data = cv2.imencode(ext, np.zeros((10, 10, 3), np.uint8))[1].tobytes()
        monkeypatch.setattr(api, "MAX_IMAGE_PIXELS", 100)
        assert not api._too_many_pixels(data), ext
        monkeypatch.setattr(api, "MAX_IMAGE_PIXELS", 99)
        assert api._too_many_pixels(data), ext
    assert not api._too_many_pixels(b"not really a png")


def test_a_50_megapixel_phone_photo_fits() -> None:
    assert 8160 * 6144 <= api.MAX_IMAGE_PIXELS
    assert os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] == str(api.MAX_IMAGE_PIXELS)


def test_detect_rejects_undecodable_image(client: TestClient,
                                          recorded: list[tuple[str, str, dict[str, object]]]) -> None:
    r = client.post("/detect", files={"file": ("a.png", b"not really a png", "image/png")})
    assert r.status_code == 400
    assert r.json()["detail"] == "Could not decode image"
    assert recorded[-1][:2] == ("detect", "rejected")


def test_detect_inference_error_is_counted_as_failed(client: TestClient,
                                                     recorded: list[tuple[str, str, dict[str, object]]],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_bgr: np.ndarray) -> dict[str, object]:
        raise RuntimeError("model exploded")

    monkeypatch.setattr(detector, "detect", boom)
    c = TestClient(api.app, raise_server_exceptions=False)
    r = c.post("/detect", files={"file": ("a.png", png(np.zeros((8, 8, 3), np.uint8)), "image/png")})
    assert r.status_code == 500
    assert recorded[-1][:2] == ("detect", "failed") and recorded[-1][2]["error"] == "model exploded"


# ── /detect/async ─────────────────────────────────────────────────────────────

def test_async_job_is_pending_until_a_worker_runs_it(client: TestClient, jobs: QueueExecutor,
                                                     recorded: list[tuple[str, str, dict[str, object]]],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "detect",
                        lambda bgr: {"image": None, "cards": [fake_card("A", 10.0), fake_card("B", 20.0)]})
    r = client.post("/detect/async", files={"file": ("a.png", png(np.zeros((8, 8, 3), np.uint8)), "image/png")})
    assert r.status_code == 202
    job_id = r.json()["job_id"]

    pending = client.get(f"/jobs/{job_id}").json()
    assert pending == {"job_id": job_id, "status": "pending", "progress": 0.0, "cards": [], "error": None}
    assert len(jobs.queued) == 1

    jobs.run_all()
    done = client.get(f"/jobs/{job_id}").json()
    assert done["status"] == "done" and done["progress"] == 1.0
    assert [c["name"] for c in done["cards"]] == ["A", "B"]
    assert recorded[-1][:2] == ("detect_async", "ok") and recorded[-1][2]["cards"] == 2


def test_async_job_grid_slices_neuron_exports(client: TestClient, jobs: QueueExecutor,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def classify(crops: list[np.ndarray], min_conf: float = 3.0) -> list[detector.Card]:
        calls.append(len(crops))
        assert min_conf == 15.0
        return [fake_card(f"card{i}", 50.0) for i in range(len(crops))]

    monkeypatch.setattr(detector, "classify_crops", classify)
    r = client.post("/detect/async", files={"file": ("n.png", png(neuron_export()), "image/png")})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "done"
    assert len(calls) == 3 and all(n > 0 for n in calls)
    assert all("section" not in c for c in job["cards"])  # no deck logic: positions only
    assert len(job["cards"]) == sum(calls)
    # Every card carries its slot's corners in the uploaded image (500 x 1000), not the upscaled band.
    tops: dict[int, int] = {}
    for c in job["cards"]:
        xs = [p[0] for p in c["corners"]]
        ys = [p[1] for p in c["corners"]]
        assert 0 <= min(xs) < max(xs) <= 500 and max(xs) - min(xs) == pytest.approx(50, abs=0.5)
        tops[round(min(ys))] = tops.get(round(min(ys)), 0) + 1
    assert tops == {100: 10, 210: 10, 600: 10, 800: 10}


def test_async_job_corners_follow_the_slot_when_low_confidence_crops_are_dropped(
        client: TestClient, jobs: QueueExecutor, monkeypatch: pytest.MonkeyPatch) -> None:
    def classify(crops: list[np.ndarray], min_conf: float = 3.0) -> list[detector.CardMatch]:
        # Keep every third crop only; "index" says which one each match is.
        return [{**fake_card(f"card{i}", 50.0), "index": i} for i in range(len(crops)) if i % 3 == 2]

    monkeypatch.setattr(detector, "classify_crops", classify)
    r = client.post("/detect/async", files={"file": ("n.png", png(neuron_export()), "image/png")})
    jobs.run_all()
    main = [c for c in client.get(f"/jobs/{r.json()['job_id']}").json()["cards"] if c["corners"][0][1] < 600]
    # Main slots 2, 5, 8 (row 1) and 11, 14, 17 (row 2): columns 2, 5, 8 then 1, 4, 7.
    assert [round(min(p[0] for p in c["corners"])) for c in main] == [100, 250, 400, 50, 200, 350]


def test_async_job_with_neuron_false_does_not_grid_slice(client: TestClient, jobs: QueueExecutor,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detector, "detect", lambda bgr: {"image": None, "cards": [fake_card("A", 50.0)]})

    def no_slicing(*_a: object, **_kw: object) -> list[object]:
        raise AssertionError("neuron=false must not use the Neuron path")

    monkeypatch.setattr(detector, "classify_crops", no_slicing)
    r = client.post("/detect/async?neuron=false", files={"file": ("n.png", png(neuron_export()), "image/png")})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "done"
    assert [c["name"] for c in job["cards"]] == ["A"]


def test_async_job_failures(client: TestClient, jobs: QueueExecutor,
                            recorded: list[tuple[str, str, dict[str, object]]],
                            monkeypatch: pytest.MonkeyPatch) -> None:
    r = client.post("/detect/async", files={"file": ("a.png", b"garbage", "image/png")})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert (job["status"], job["error"]) == ("failed", "Could not decode image")
    assert recorded[-1][:2] == ("detect_async", "rejected")

    def boom(_bgr: np.ndarray) -> dict[str, object]:
        raise RuntimeError("cuda gone")

    monkeypatch.setattr(detector, "detect", boom)
    r = client.post("/detect/async", files={"file": ("a.png", png(np.zeros((8, 8, 3), np.uint8)), "image/png")})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert (job["status"], job["error"]) == ("failed", "cuda gone")
    assert recorded[-1][:2] == ("detect_async", "failed")


def test_async_rejects_bad_uploads_without_queueing(client: TestClient, jobs: QueueExecutor,
                                                    recorded: list[tuple[str, str, dict[str, object]]],
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    r = client.post("/detect/async", files={"file": ("a.txt", b"hi", "text/plain")})
    assert r.status_code == 400 and r.json()["detail"] == "File must be an image"
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 4)
    r = client.post("/detect/async", files={"file": ("a.png", b"12345", "image/png")})
    assert r.status_code == 413 and r.json()["detail"] == "File too large (max 50MB)"
    assert jobs.queued == []
    assert [(e, o, kw.get("status")) for e, o, kw in recorded] == [
        ("detect_async", "rejected", 400),
        ("detect_async", "rejected", 413),
    ]


def test_job_pool_is_bounded() -> None:
    import concurrent.futures

    assert isinstance(api._jobs, concurrent.futures.ThreadPoolExecutor)
    assert api._jobs._max_workers == api.JOB_WORKERS >= 1


# ── /detect/youtube ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtube.com/watch?v=abc&t=10",
    "https://m.youtube.com/watch?v=abc",
    "https://youtu.be/abc",
])
def test_youtube_url_accepted(url: str, client: TestClient, jobs: QueueExecutor) -> None:
    r = client.post("/detect/youtube", json={"url": url})
    assert r.status_code == 202
    assert client.get(f"/jobs/{r.json()['job_id']}").json()["status"] == "pending"
    fn, args = jobs.queued[0]
    assert fn is api._download_and_process and args[1:] == (url, api.FRAME_STEP, None)


@pytest.mark.parametrize("url", [
    "http://www.youtube.com/watch?v=abc",
    "https://youtube.com.evil.example/watch?v=abc",
    "https://evil.example/?u=https://youtu.be/abc",
    "https://www.youtube.com/playlist?list=x",
    "file:///etc/passwd",
])
def test_youtube_url_rejected(url: str, client: TestClient, jobs: QueueExecutor,
                              recorded: list[tuple[str, str, dict[str, object]]]) -> None:
    r = client.post("/detect/youtube", json={"url": url})
    assert r.status_code == 400 and r.json()["detail"] == "Invalid YouTube URL"
    assert jobs.queued == []
    assert recorded[-1][:2] == ("youtube", "rejected")


def test_youtube_frame_step_is_bounded(client: TestClient) -> None:
    r = client.post("/detect/youtube", json={"url": "https://youtu.be/a", "frame_step": 0})
    assert r.status_code == 422


def write_video(path: Path, frames: int) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, (32, 24))
    assert out.isOpened()
    for i in range(frames):
        out.write(np.full((24, 32, 3), i * 10, np.uint8))
    out.release()


def test_scan_video_samples_every_nth_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "v.avi"
    write_video(video, 10)
    detected: list[np.ndarray] = []
    confs = iter([10.0, 30.0, 20.0, 40.0])

    def fake_detect(frame: np.ndarray) -> dict[str, object]:
        detected.append(frame)
        c = next(confs)
        return {"image": None, "cards": [fake_card("X" if c != 40.0 else "Y", c)]}

    monkeypatch.setattr(detector, "detect", fake_detect)
    progress: list[float] = []
    seen = api._scan_video(str(video), 3, lambda p, _seen: progress.append(p))
    # frames 0, 3, 6, 9 are decoded; progress is frame_idx / total
    assert len(detected) == 4 and all(f.shape == (24, 32, 3) for f in detected)
    assert progress == [0.0, 0.3, 0.6, 0.9]
    assert seen["X"]["conf"] == 30.0 and seen["Y"]["conf"] == 40.0


def test_youtube_job_end_to_end(tmp_path: Path, client: TestClient, jobs: QueueExecutor,
                                recorded: list[tuple[str, str, dict[str, object]]],
                                monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src.avi"
    write_video(src, 6)
    downloaded: list[str] = []

    def fake_download(_url: str, out: str) -> None:
        assert not os.path.exists(out)  # yt-dlp skips the download if the target exists
        downloaded.append(out)
        Path(out).write_bytes(src.read_bytes())

    confs = iter([5.0, 60.0])
    monkeypatch.setattr(video, "download_youtube", fake_download)
    monkeypatch.setattr(detector, "detect",
                        lambda f: {"image": None, "cards": [fake_card(f"c{next(confs)}", 1.0)]})
    r = client.post("/detect/youtube", json={"url": "https://youtu.be/abc", "frame_step": 3})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert job["status"] == "done" and job["progress"] == 1.0
    assert sorted(c["name"] for c in job["cards"]) == ["c5.0", "c60.0"]
    assert recorded[-1][:2] == ("youtube", "ok") and recorded[-1][2]["cards"] == 2
    assert not os.path.exists(os.path.dirname(downloaded[0]))  # temp dir cleaned up


def test_youtube_job_download_error_fails_the_job(client: TestClient, jobs: QueueExecutor,
                                                  recorded: list[tuple[str, str, dict[str, object]]],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_url: str, out: str) -> None:
        raise RuntimeError("Video too long")

    monkeypatch.setattr(video, "download_youtube", fail)
    r = client.post("/detect/youtube", json={"url": "https://youtu.be/abc"})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert (job["status"], job["error"]) == ("failed", "Video too long")
    assert recorded[-1][:2] == ("youtube", "failed")


def test_youtube_job_without_output_fails(client: TestClient, jobs: QueueExecutor,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video, "download_youtube", lambda _url, out: None)
    r = client.post("/detect/youtube", json={"url": "https://youtu.be/abc"})
    jobs.run_all()
    job = client.get(f"/jobs/{r.json()['job_id']}").json()
    assert (job["status"], job["error"]) == ("failed", "Download produced no output")


def test_jobs_are_stored_with_ttl(client: TestClient, fake_rdb: FakeRedis, jobs: QueueExecutor) -> None:
    r = client.post("/detect/youtube", json={"url": "https://youtu.be/abc"})
    key = api._job_key(r.json()["job_id"])
    assert fake_rdb.ttls[key] == api.JOB_TTL
    assert json.loads(fake_rdb.data[key])["status"] == "pending"
