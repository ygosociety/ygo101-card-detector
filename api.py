# SPDX-License-Identifier: AGPL-3.0-or-later
"""
ygo-card-detector API

POST /detect              — detect cards in an uploaded image
POST /detect/async        — start async image job (Neuron exports grid-sliced unless ?neuron=false), returns job_id
POST /detect/youtube      — start async video job, returns job_id
GET  /jobs/{job_id}       — poll job status + results
GET  /health              — health check
GET  /admin/stats         — request/outcome metrics

Internal service: only ygo101-api reaches it (no published port, no CORS).
When DETECTOR_INTERNAL_SECRET is set, every request except GET /health must
carry it in X-Internal-Secret (the API proxy adds it). During a rotation
DETECTOR_INTERNAL_SECRET_PREVIOUS is accepted as well.

Card ids: card_id is the catalogue card id, image_id the matched art (they
differ for alternate arts). conf is 0-100; resolved applies the detector's
confidence floor (min_conf, 0-100, default YGO_MIN_RESOLVE_CONF).
"""

from __future__ import annotations
import hmac
import io
import json
import logging
import os
import sys
import tempfile
import uuid
import re
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NotRequired, TypedDict

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ygo-detector")

# The largest picture read, in pixels: a phone's 50 megapixel photo (up to 8160 x 6144) fits.
MAX_IMAGE_PIXELS = 50 * 1024 * 1024
# OpenCV keeps to the same limit for the formats Pillow does not know. It reads this on import.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))

import cv2
import numpy as np
import redis
from PIL import Image
from fastapi import FastAPI, File, Query, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

sys.path.insert(0, str(Path(__file__).parent))
import detector
import neuron
import stats
import video

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
JOB_TTL = 60 * 60 * 2  # 2 hours
FRAME_STEP = int(os.getenv("YGO_FRAME_STEP", "30"))
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
# A whole request body: one upload plus multipart framing. A larger declared
# body is refused before any of it is read.
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024
# Background jobs share one torch model on a CPU box: run at most this many at
# once and keep the rest queued as 'pending' until a worker picks them up.
JOB_WORKERS = max(1, int(os.getenv("YGO_JOB_WORKERS", "2")))
YOUTUBE_URL_RE = re.compile(r"^https://(?:www\.|m\.)?youtube\.com/watch\?|^https://youtu\.be/")

rdb = redis.from_url(REDIS_URL, decode_responses=True)
_jobs = ThreadPoolExecutor(max_workers=JOB_WORKERS, thread_name_prefix="detector-job")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    detector.load()
    yield
    # Drop queued jobs on shutdown; a running one finishes or dies with the process.
    _jobs.shutdown(wait=False, cancel_futures=True)


# ── internal-only guard ───────────────────────────────────────────────────────

INTERNAL_SECRET_ENV = "DETECTOR_INTERNAL_SECRET"
INTERNAL_SECRET_PREVIOUS_ENV = "DETECTOR_INTERNAL_SECRET_PREVIOUS"
INTERNAL_HEADER = b"x-internal-secret"
# The container healthcheck and the API's metrics probe call /health without the secret.
OPEN_PATHS = frozenset({"/health"})


def _internal_secrets() -> list[bytes]:
    """Accepted secrets: the current one, plus the previous one during a rotation. Empty = guard off."""
    return [v.encode() for v in (os.getenv(INTERNAL_SECRET_ENV, ""),
                                 os.getenv(INTERNAL_SECRET_PREVIOUS_ENV, "")) if v]


def _secret_ok(got: bytes, secrets: list[bytes]) -> bool:
    ok = False
    for secret in secrets:  # constant-time compare against every secret, no early exit
        ok = hmac.compare_digest(got, secret) or ok
    return ok


class InternalGuard:
    """
    Pure ASGI middleware, so a refused request is answered before its body is read:
    - with DETECTOR_INTERNAL_SECRET set, a missing or wrong X-Internal-Secret gets 401
      (every path except OPEN_PATHS);
    - a declared Content-Length over MAX_BODY_BYTES gets 413;
    - a streamed body is cut off with 413 as soon as it passes MAX_BODY_BYTES.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers: dict[bytes, bytes] = {k.lower(): v for k, v in scope.get("headers", [])}
        secrets = _internal_secrets()
        if secrets and scope.get("path", "") not in OPEN_PATHS:
            if not _secret_ok(headers.get(INTERNAL_HEADER, b""), secrets):
                await JSONResponse({"detail": "Unauthorized"}, status_code=401)(scope, receive, send)
                return
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > MAX_BODY_BYTES
            except ValueError:
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if too_big:
                await JSONResponse({"detail": "File too large (max 50MB)"}, status_code=413)(scope, receive, send)
                return
        await self.app(scope, _capped_receive(receive, MAX_BODY_BYTES), send)

def _capped_receive(receive: Receive, limit: int) -> Receive:
    """
    receive() that stops a streamed body (chunked, no Content-Length) once it passes
    limit: it raises a 413 HTTPException, which FastAPI's body parsing re-raises
    as is, so the rest of the body is never read or spooled.
    """
    total = 0

    async def capped() -> Message:
        nonlocal total
        message = await receive()
        if message["type"] == "http.request":
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(status_code=413, detail="File too large (max 50MB)")
        return message

    return capped


# No CORS: browsers never call this service directly; ygo101-api proxies it
# (and strips upstream CORS headers).
app = FastAPI(title="ygo-card-detector", version="1.3.0", lifespan=lifespan)
app.add_middleware(InternalGuard)


# ── models ────────────────────────────────────────────────────────────────────


class Prediction(BaseModel):
    name: str
    conf: float


class CardResult(BaseModel):
    name: str
    card_id: int | None = Field(default=None, description="Catalogue card id (alternate arts mapped to their card)")
    image_id: int | None = Field(default=None, description="Card art the classifier matched (label suffix)")
    conf: float = Field(description="Confidence, 0-100")
    resolved: bool = Field(default=False, description="card_id is a catalogue card and conf >= min_conf")
    top_k: list[Prediction]
    corners: list[tuple[float, float]] | None = Field(
        default=None,
        description="The card's 4 corners (x, y) in the uploaded image's pixels; images only, not videos")


class DetectResponse(BaseModel):
    classifier: str
    cards: list[CardResult]


class YoutubeRequest(BaseModel):
    url: str
    frame_step: int = Field(default=FRAME_STEP, ge=1, le=1000)
    min_conf: float | None = Field(default=None, ge=0, le=100,
                                   description="Resolve floor, 0-100 (default YGO_MIN_RESOLVE_CONF)")


class JobResponse(BaseModel):
    job_id: str
    status: str           # pending | processing | done | failed
    progress: float       # 0.0 – 1.0
    cards: list[CardResult]
    error: str | None


# ── helpers ───────────────────────────────────────────────────────────────────


class CardDict(TypedDict):  # a card as returned to clients (the JSON form of CardResult)
    name: str
    card_id: int | None
    image_id: int | None
    conf: float
    resolved: bool
    top_k: list[dict[str, str | float]]
    corners: NotRequired[list[tuple[float, float]]]


class JobData(TypedDict):  # a job as stored in Redis (JobResponse without the id)
    status: str
    progress: float
    cards: list[CardDict]
    error: str | None


def _job_key(job_id: str) -> str:
    return f"ygo:detector:job:{job_id}"


def _write_job(job_id: str, data: JobData) -> None:
    rdb.setex(_job_key(job_id), JOB_TTL, json.dumps(data))


def _read_job(job_id: str) -> JobData | None:
    raw = rdb.get(_job_key(job_id))
    return json.loads(raw) if isinstance(raw, str) and raw else None


def _job(status: str, progress: float = 0.0, cards: list[CardDict] | None = None,
         error: str | None = None) -> JobData:
    return {"status": status, "progress": progress, "cards": cards or [], "error": error}


def _min_conf(min_conf: float | None) -> float:
    return detector.MIN_RESOLVE_CONF if min_conf is None else min_conf


def _card_to_dict(card: detector.CardMatch, min_conf: float | None = None,
                  corners: list[tuple[float, float]] | None = None) -> CardDict:
    """
    A card as clients get it. corners (original-image pixels) default to the card's own
    (detect() sets them); a video passes [] since one frame's position means nothing there.
    """
    card_id = card.get("card_id")
    pts = card.get("corners") if corners is None else corners
    out: CardDict = {
        "name": card["name"],
        "card_id": card_id,
        "image_id": card.get("image_id"),
        "conf": round(card["conf"], 2),
        "resolved": detector.is_resolved(card_id, card["conf"], _min_conf(min_conf), card.get("box_px")),
        "top_k": [{"name": p["name"], "conf": round(p["conf"], 2)} for p in card["top_k"]],
    }
    if pts:
        out["corners"] = [(round(float(x), 1), round(float(y), 1)) for x, y in pts]
    return out


# ── Neuron export detection (preprocessing: see neuron.py) ────────────────────

NeuronSection = neuron.NeuronSection
_card_bands = neuron.card_bands
_detect_neuron_sections = neuron.detect_sections


def _slice_neuron_section(section_img: np.ndarray, cards_per_row: int = neuron.CARDS_PER_ROW) -> list[np.ndarray]:
    """The card slot crops of a Neuron deck section (neuron.slice_section without the rectangles)."""
    return [s["crop"] for s in neuron.slice_section(section_img, cards_per_row)]


# ── detection ─────────────────────────────────────────────────────────────────


def _decode(data: bytes) -> np.ndarray | None:
    """Decode image bytes to BGR, or None when OpenCV cannot read them."""
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as e:
        log.warning(f"OpenCV could not read an image: {e}")
        return None


def _too_many_pixels(data: bytes) -> bool:
    """True when the image's header says it is larger than MAX_IMAGE_PIXELS. Decodes nothing."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.width * image.height > MAX_IMAGE_PIXELS
    except Image.DecompressionBombError:
        return True
    except Exception:  # not a format Pillow knows, or a broken file: _decode answers for it
        return False


def _classify_neuron(sections: list[NeuronSection], tag: str,
                     min_conf: float | None = None) -> list[CardDict]:
    """Grid-slice each Neuron deck section and classify the non-blank slots."""
    log.info(f"[{tag}] Neuron export detected — processing {len(sections)} section(s) via grid slicing")
    cards: list[CardDict] = []
    for sec in sections:
        all_slots = neuron.slice_section(sec["img"])
        # Skip blank/empty slots: low pixel variance = no card art (background tile)
        slots = [s for s in all_slots if cv2.cvtColor(s["crop"], cv2.COLOR_BGR2GRAY).astype(np.float32).var() > 500]
        log.info(f"[{tag}] band {sec['band']}: {len(all_slots)} crops sliced, {len(slots)} non-blank")
        classified = detector.classify_crops([s["crop"] for s in slots], min_conf=15.0)
        for pos, c in enumerate(classified):
            # classify_crops drops low-confidence crops; "index" says which slot a match is.
            slot = slots[c.get("index", pos)]
            cards.append(_card_to_dict(c, min_conf=min_conf,
                                       corners=neuron.to_original(slot["rect"], sec)))
    return cards


def _detect_bgr(bgr: np.ndarray, tag: str, neuron: bool = True,
                min_conf: float | None = None) -> list[CardDict]:
    """
    Detect the cards in one decoded image. Blocking (torch inference): call it from a worker thread.
    neuron=True grid-slices Neuron deck exports first. Sync /detect passes False: it never
    did the Neuron check, and a dark-topped photo must not be routed to the grid slicer.
    """
    if neuron:
        sections = _detect_neuron_sections(bgr)
        if sections:
            return _classify_neuron(sections, tag, min_conf)
    result = detector.detect(bgr)
    return [_card_to_dict(c, min_conf=min_conf) for c in result["cards"]]


def _sorted_cards(seen: dict[str, detector.Card], min_conf: float | None = None) -> list[CardDict]:
    return sorted([_card_to_dict(c, min_conf=min_conf, corners=[]) for c in seen.values()], key=lambda c: -c["conf"])


def _scan_video(path: str, frame_step: int,
                on_frame: Callable[[float, dict[str, detector.Card]], None]) -> dict[str, detector.Card]:
    """
    Detect cards on every frame_step-th frame and keep the best match per card name.
    Skipped frames are only grabbed, not decoded. on_frame(progress, seen) runs per sampled frame.
    """
    seen: dict[str, detector.Card] = {}
    for frame_idx, total, frame in video.sampled_frames(path, frame_step):
        detector.keep_best(seen, detector.detect(frame)["cards"])
        on_frame(min(frame_idx / total, 1.0), seen)
    return seen


# ── background worker ─────────────────────────────────────────────────────────


def _run_detect_job(job_id: str, data: bytes, min_conf: float | None = None,
                    neuron: bool = True) -> None:
    t0 = time.monotonic()
    try:
        _write_job(job_id, _job("processing"))
        bgr = _decode(data)
        if bgr is None:
            _write_job(job_id, _job("failed", error="Could not decode image"))
            stats.record(rdb, "detect_async", "rejected", ms=(time.monotonic() - t0) * 1000)
            return

        cards = _detect_bgr(bgr, f"job:{job_id}", neuron=neuron, min_conf=min_conf)
        _write_job(job_id, _job("done", 1.0, cards))
        stats.record(rdb, "detect_async", "ok", ms=(time.monotonic() - t0) * 1000, cards=len(cards))
    except Exception as e:
        _write_job(job_id, _job("failed", error=str(e)))
        log.exception(f"[job:{job_id}] detect failed")
        stats.record(rdb, "detect_async", "failed", ms=(time.monotonic() - t0) * 1000, error=str(e))


def _download_and_process(job_id: str, url: str, frame_step: int,
                          min_conf: float | None = None) -> None:
    t0 = time.monotonic()

    def on_frame(progress: float, seen: dict[str, detector.Card]) -> None:
        _write_job(job_id, _job("processing", round(progress, 3), _sorted_cards(seen, min_conf)))

    try:
        _write_job(job_id, _job("processing"))
        # A private directory, not a pre-created file: yt-dlp skips the download
        # when its target already exists. It also collects yt-dlp's part files.
        with tempfile.TemporaryDirectory(prefix="ygo-yt-", ignore_cleanup_errors=True) as tmp_dir:
            tmp = os.path.join(tmp_dir, "video.mp4")
            video.download_youtube(url, tmp)
            if not os.path.exists(tmp):
                _write_job(job_id, _job("failed", error="Download produced no output"))
                stats.record(rdb, "youtube", "failed", ms=(time.monotonic() - t0) * 1000,
                             error="Download produced no output")
                return
            seen = _scan_video(tmp, frame_step, on_frame)
        _write_job(job_id, _job("done", 1.0, _sorted_cards(seen, min_conf)))
        stats.record(rdb, "youtube", "ok", ms=(time.monotonic() - t0) * 1000, cards=len(seen))
    except Exception as e:
        _write_job(job_id, _job("failed", error=str(e)))
        log.exception(f"[job:{job_id}] youtube job failed")
        stats.record(rdb, "youtube", "failed", ms=(time.monotonic() - t0) * 1000, error=str(e))


def _submit_job(fn: Callable[..., None], *args: object) -> str:
    """Queue fn(job_id, *args) on the bounded worker pool; the job stays 'pending' until it starts."""
    job_id = str(uuid.uuid4())
    _write_job(job_id, _job("pending"))
    _jobs.submit(fn, job_id, *args)
    return job_id


async def _read_upload(file: UploadFile, endpoint: str) -> bytes:
    """Validate an uploaded image (content type, file size, picture size) and return its bytes."""
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    # Check file size
    if file.size and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 50MB)")
    if await run_in_threadpool(_too_many_pixels, data):
        raise HTTPException(status_code=413, detail="Image too large (max 50 megapixels). Please send a smaller one.")
    log.info(f"[/{endpoint.replace('_', '/')}] received {len(data)/1024:.1f} KB image")
    return data


# ── endpoints ─────────────────────────────────────────────────────────────────


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", **detector.info()}


_MIN_CONF_QUERY = Query(default=None, ge=0, le=100,
                        description="Resolve floor, 0-100 (default YGO_MIN_RESOLVE_CONF)")


@app.post("/detect", response_model=DetectResponse)
async def detect_image(file: UploadFile = File(...),
                       min_conf: float | None = _MIN_CONF_QUERY) -> DetectResponse:
    t0 = time.monotonic()
    try:
        response = await _detect_image(file, min_conf)
    except HTTPException as e:
        stats.record(rdb, "detect", "rejected" if e.status_code < 500 else "failed",
                     ms=(time.monotonic() - t0) * 1000, error=str(e.detail), status=e.status_code)
        raise
    except Exception as e:
        log.exception("[/detect] failed")
        stats.record(rdb, "detect", "failed", ms=(time.monotonic() - t0) * 1000, error=str(e), status=500)
        raise
    stats.record(rdb, "detect", "ok", ms=(time.monotonic() - t0) * 1000, cards=len(response.cards))
    return response


async def _detect_image(file: UploadFile, min_conf: float | None = None) -> DetectResponse:
    data = await _read_upload(file, "detect")
    # Decode and inference are CPU-bound: run them off the event loop so
    # /health, job polling and other uploads keep being served meanwhile.
    bgr = await run_in_threadpool(_decode, data)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    cards = await run_in_threadpool(_detect_bgr, bgr, "/detect", False, min_conf)
    log.info(f"[/detect] returning {len(cards)} card(s)")

    return DetectResponse(
        classifier=detector.info()["classifier"],
        cards=[CardResult.model_validate(c) for c in cards],
    )


@app.post("/detect/async", status_code=202)
async def detect_image_async(file: UploadFile = File(...),
                             min_conf: float | None = _MIN_CONF_QUERY,
                             neuron: bool = Query(default=True, description=(
                                 "Grid-slice Neuron deck exports. false = plain detect(), like sync "
                                 "/detect: for photos, which a dark top could misroute."))) -> dict[str, str]:
    try:
        data = await _read_upload(file, "detect_async")
    except HTTPException as e:
        # A caller error (bad input): counted as rejected, not as a failure.
        stats.record(rdb, "detect_async", "rejected", status=e.status_code)
        raise
    return {"job_id": _submit_job(_run_detect_job, data, min_conf, neuron)}


@app.post("/detect/youtube", status_code=202)
def detect_youtube(body: YoutubeRequest) -> dict[str, str]:
    # Validate YouTube URL
    if not YOUTUBE_URL_RE.match(body.url):
        stats.record(rdb, "youtube", "rejected", status=400)
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")
    return {"job_id": _submit_job(_download_and_process, body.url, body.frame_step, body.min_conf)}


@app.get("/admin/stats")
def admin_stats() -> dict[str, object]:
    """Request/outcome metrics for the admin dashboard (the API only proxies this to admins)."""
    out: dict[str, object] = stats.summary(rdb)
    out["model"] = detector.info()
    return out


@app.get("/jobs/{job_id}", response_model=JobResponse)
def get_job(job_id: str) -> JobResponse:
    job = _read_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResponse.model_validate({"job_id": job_id, **job})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
