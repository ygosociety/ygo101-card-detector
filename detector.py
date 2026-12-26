# SPDX-License-Identifier: AGPL-3.0-or-later
"""
YGO card detector — importable API.

Usage:
    from detector import detect, load

    # optional: pre-load models (otherwise loaded on first detect call)
    load()

    result = detect("screenshot.png")
    for card in result["cards"]:
        print(card["name"], card["conf"])

detect() accepts a file path, numpy BGR array, or PIL Image.
Returns a DetectResult dict: "image" (annotated RGB array) and "cards"
(one Card dict per identified card).

info() reports which classifier is active and whether the models are loaded.
"""

from __future__ import annotations
import html
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict, Union
import numpy as np

import art_hash
import card_ids
import video

if TYPE_CHECKING:
    import torch
    from PIL import Image as PILImage
    from transformers import ImageClassificationPipeline
    from ultralytics import YOLO

log = logging.getLogger("ygo-detector")

ImageInput = Union[str, Path, np.ndarray, "PILImage.Image"]

DEFAULT_FRAME_STEP = int(os.getenv("YGO_FRAME_STEP", "30"))

# Crops per encoder forward pass; bounds peak memory for large batches
# (a Neuron deck export sends 40-75 crops at once).
CLASSIFY_BATCH_SIZE = 32

# Confidence is on a 0-100 scale everywhere in this service. A result is
# "resolved" (safe to treat as that card, e.g. add it to a collection) when it
# maps to a catalogue card and its confidence reaches this floor.
MIN_RESOLVE_CONF = float(os.getenv("YGO_MIN_RESOLVE_CONF", "15.0"))

# Small cards (a box SMALL_BOX_MIN_PX to SMALL_BOX_PX pixels tall in the photo, e.g. a
# 60 px card in a phone screenshot of a deck) get a lower confidence on the same answer:
# on the bench's half-size deck exports (bench/bench.py --scales 0.5) top-1 stays 93%
# right but only half clear 15. Their floor is SMALL_BOX_CONF_SHARE of the floor
# (15 -> 6: 98% precision there). Tinier boxes keep the normal floor: at ~44 px the
# lower one let 7% wrong cards through. Every crop under SMALL_BOX_PX is blurred a
# little (sigma SMALL_BOX_BLUR) before classifying: the classifier was trained on clean
# renders, and the upscaled crop's JPEG blocks cost it confidence.
SMALL_BOX_PX = float(os.getenv("YGO_SMALL_BOX_PX", "90"))
SMALL_BOX_MIN_PX = float(os.getenv("YGO_SMALL_BOX_MIN_PX", "55"))
SMALL_BOX_CONF_SHARE = float(os.getenv("YGO_SMALL_BOX_CONF_SHARE", "0.4"))
SMALL_BOX_BLUR = float(os.getenv("YGO_SMALL_BOX_BLUR", "1.5"))

# detect() classifies every box at rotation 0 and retries 90/180/270 only when
# the top-1 confidence (0-100, like Card.conf) is below this.
ROTATION_RETRY_CONF = float(os.getenv("YGO_ROTATION_RETRY_CONF", "15.0"))
# cv2.rotate codes: ROTATE_90_CLOCKWISE, ROTATE_180, ROTATE_90_COUNTERCLOCKWISE.
_RETRY_ROTATIONS = (0, 1, 2)

# Crop retry: a card still under CROP_RETRY_CONF (resolve_floor of it for a small box) after
# the rotation retry is cropped once more from the source image, its box shrunk by
# CROP_RETRY_SHRINK (on small or blurry cards the YOLO box often takes in some table or
# sleeve, which costs the classifier more than a trimmed frame). The new crop wins only
# when its top-1 is more confident and reaches CROP_RETRY_ACCEPT, the full floor even for
# a small box: lower accept floors let wrong cards through at half size. One retry per
# card and at most CROP_RETRY_MAX cards per image, the most confident first (the ones a
# retry can still lift over the floor), in one classifier batch; 0 turns it off. A card
# already resolved (MIN_RESOLVE_CONF) is never retried, whatever CROP_RETRY_CONF says. On the bench (bench/bench.py, 16 deck exports
# at 4 sizes) it adds recall at every size and no wrong card; padded, sharpened, bicubic
# and re-blurred crops added wrong cards or nothing, and retries past the first 8 cards
# of an image found nothing more.
CROP_RETRY_CONF = float(os.getenv("YGO_CROP_RETRY_CONF", "15.0"))
CROP_RETRY_MAX = int(os.getenv("YGO_CROP_RETRY_MAX", "8"))
# Clamped to [0, 0.4]: a shrink near 1 collapses the box.
CROP_RETRY_SHRINK = min(max(float(os.getenv("YGO_CROP_RETRY_SHRINK", "0.12")), 0.0), 0.4)
CROP_RETRY_ACCEPT = float(os.getenv("YGO_CROP_RETRY_ACCEPT", "15.0"))
_CROP_SIZE = 224
_CROP_OUT = np.array([[_CROP_SIZE, _CROP_SIZE], [_CROP_SIZE, 0], [0, 0], [0, _CROP_SIZE]], dtype=np.float32)

# ViT backbone of both classifiers. build_index.py embeds with it too: the index
# is only valid for queries embedded by the same model.
VIT_ID = "google/vit-base-patch16-224-in21k"

ClassifierName = Literal["ygo101-index", "HichTala/draw2"]


class Prediction(TypedDict):
    """One raw classifier candidate; label is "Name-Words-<id>"."""
    label: str
    score: float


class TopK(TypedDict):
    name: str
    conf: float


class CardSummary(TypedDict):
    """Best sighting of a card in a video (detect_youtube)."""
    name: str
    conf: float
    top_k: list[TopK]


class CardMatch(CardSummary):
    """
    A classified crop (classify_crops).

    card_id is the catalogue card id; image_id is the art the classifier matched
    (the label suffix). They differ for alternate arts.
    """
    card_id: int | None
    image_id: int | None
    # detect() only: the box's height in pixels (resolve_floor).
    box_px: NotRequired[float]
    # detect() only: the box's 4 corners (x, y) in the input image's pixels, in YOLO's order.
    corners: NotRequired[list[tuple[float, float]]]
    # classify_crops() only: the position of the crop this match is for (low ones are dropped).
    index: NotRequired[int]


class Card(CardMatch):
    """A card found by detect(): a CardMatch plus its box index and crop."""
    box: int
    crop: np.ndarray


class DetectResult(TypedDict):
    image: np.ndarray
    cards: list[Card]


class DetectorInfo(TypedDict):
    classifier: ClassifierName
    models_loaded: bool
    id_map_entries: int
    art_index_entries: int  # 0 = no art index, every card goes to the classifier


class _EncoderOutput(Protocol):
    last_hidden_state: torch.Tensor


class _Encoder(Protocol):
    def __call__(self, **inputs: torch.Tensor) -> _EncoderOutput: ...


class _ProcessorBatch(Protocol):
    def to(self, device: str) -> Mapping[str, torch.Tensor]: ...


class _Processor(Protocol):
    def __call__(self, *, images: list[PILImage.Image], return_tensors: str) -> _ProcessorBatch: ...


class _IndexClassifier(TypedDict):
    type: Literal["index"]
    embeddings: np.ndarray
    labels: list[str]
    names: list[str]
    processor: _Processor
    encoder: _Encoder
    device: str


Classifier = Union[_IndexClassifier, "ImageClassificationPipeline"]


class _Models(TypedDict):
    yolo: YOLO
    classifier: Classifier
    configs: dict[str, float]
    device: str
    # None: no art index (or switched off), every card goes to the classifier.
    art_index: NotRequired[art_hash.ArtIndex | None]


_models: _Models | None = None
# The YOLO predictor and the ViT classifier are shared module state and are not
# thread-safe (Ultralytics keeps per-call predictor/batch state on the instance).
# The API runs detect() from a threadpool and from job workers at once, so every
# inference goes through _model_lock. _load_lock keeps concurrent first calls
# from loading the models twice.
_model_lock = threading.Lock()
_load_lock = threading.Lock()
_id_map: card_ids.IdMap | None = None
_INDEX_DIR = Path(__file__).parent / "index"
_index_files_exist = (_INDEX_DIR / "embeddings.npy").exists() and (_INDEX_DIR / "labels.json").exists()
_use_index_env = os.getenv("YGO_USE_INDEX", "false").lower()
_USING_INDEX = _index_files_exist and _use_index_env not in ("false", "0", "no")


def using_index() -> bool:
    """True when classification uses the local ygo101 nearest-neighbour index."""
    return _USING_INDEX


def info() -> DetectorInfo:
    """Which classifier is active and whether load() has completed."""
    art_index = _models.get("art_index") if _models is not None else None
    return {
        "classifier": "ygo101-index" if _USING_INDEX else "HichTala/draw2",
        "models_loaded": _models is not None,
        "id_map_entries": len(_id_map) if _id_map is not None else 0,
        "art_index_entries": art_index.entries if art_index else 0,
    }


def id_map() -> card_ids.IdMap:
    """The image id -> card id map, read once on first use."""
    global _id_map
    if _id_map is None:
        _id_map = card_ids.load()
    return _id_map


def parse_label(label: str) -> tuple[str, int | None]:
    """
    Split a classifier label "Name-Words-<image_id>" into ("Name Words", image_id).

    The suffix is an IMAGE id (one per card art), not necessarily the card id:
    use resolve_label for the catalogue card id.
    Labels without a numeric id suffix keep every part in the name and give id None.
    HTML entities some labels carry ("The-Fallen-&amp;-The-Virtuous") are decoded.
    """
    parts = label.split("-")
    image_id = int(parts[-1]) if parts[-1].isdigit() else None
    name = html.unescape(" ".join(parts[:-1] if image_id is not None else parts))
    return name, image_id


def resolve_label(label: str) -> tuple[str, int | None, int | None]:
    """("Name Words", catalogue card_id, image_id) for a classifier label."""
    name, image_id = parse_label(label)
    return name, id_map().card_id(image_id), image_id


def resolve_floor(min_conf: float = MIN_RESOLVE_CONF, box_px: float | None = None) -> float:
    """The confidence floor for a card: min_conf, or its SMALL_BOX_CONF_SHARE for a box SMALL_BOX_MIN_PX to SMALL_BOX_PX tall."""
    if box_px is not None and SMALL_BOX_MIN_PX <= box_px < SMALL_BOX_PX:
        return min_conf * SMALL_BOX_CONF_SHARE
    return min_conf


def is_resolved(card_id: int | None, conf: float, min_conf: float = MIN_RESOLVE_CONF,
                box_px: float | None = None) -> bool:
    """The detector's resolve rule: a catalogue card id and conf >= its floor (resolve_floor; both 0-100)."""
    return card_id is not None and card_id > 0 and conf >= resolve_floor(min_conf, box_px)


def pick_device() -> str:
    """The best available torch device: cuda, then mps, then cpu."""
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load() -> None:
    """Pre-load models. Called automatically on first detect() if not called explicitly."""
    if _models is not None:
        return
    with _load_lock:
        if _models is None:
            _load_models()


def _load_models() -> None:
    global _models
    import json
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, AutoModel, pipeline

    device = pick_device()
    id_map()

    config_path = hf_hub_download(repo_id="HichTala/draw2", filename="draw_config.json")
    with open(config_path) as f:
        configs = json.load(f)

    yolo_path = hf_hub_download(repo_id="HichTala/draw2", filename="ygo_yolo.pt")
    yolo = YOLO(yolo_path)

    classifier: Classifier
    if _USING_INDEX:
        embeddings = np.load(_INDEX_DIR / "embeddings.npy")
        with open(_INDEX_DIR / "labels.json") as f:
            meta = json.load(f)
        processor = AutoImageProcessor.from_pretrained(VIT_ID, use_fast=True)
        encoder = AutoModel.from_pretrained(VIT_ID).to(device)
        encoder.train(False)
        classifier = {
            "type": "index",
            "embeddings": embeddings,
            "labels": meta["labels"],
            "names": meta["names"],
            "processor": processor,
            "encoder": encoder,
            "device": device,
        }
    else:
        image_processor = AutoImageProcessor.from_pretrained(VIT_ID, use_fast=True)
        classifier = pipeline(
            "image-classification",
            model="HichTala/draw2",
            image_processor=image_processor,
            device_map=device,
        )

    _models = {"yolo": yolo, "classifier": classifier, "configs": configs, "device": device,
               "art_index": art_hash.load(id_map())}


def _loaded() -> _Models:
    load()
    if _models is None:  # load() either sets it or raises
        raise RuntimeError("detector models failed to load")
    return _models


def _top_k(preds: list[Prediction]) -> list[TopK]:
    return [{"name": parse_label(p["label"])[0], "conf": p["score"] * 100} for p in preds]


def detect(image: ImageInput, top_k: int = 5) -> DetectResult:
    """
    Detect and identify YGO cards in an image.

    Args:
        image:  file path (str/Path), BGR numpy array, or PIL Image
        top_k:  number of candidate predictions to return per card

    Returns:
        dict with keys:
          image   ndarray — annotated RGB image with bounding boxes and labels
          cards   list    — one dict per detected card:
                              name    str        — card name
                              card_id  int | None — catalogue card id (alt arts mapped to their card)
                              image_id int | None — matched art (the label suffix)
                              conf    float      — confidence 0-100
                              top_k   list       — [{"name": str, "conf": float}, ...]
                              crop    ndarray    — 224x224 RGB crop of the card
                              box     int        — detection index (1-based)
                              corners list       — the box's 4 (x, y) corners in the input's pixels
    """
    import cv2
    models = _loaded()
    yolo = models["yolo"]
    classifier = models["classifier"]

    # normalise input to BGR numpy array
    if isinstance(image, (str, Path)):
        bgr = cv2.imread(str(image))
        if bgr is None:
            raise ValueError(f"Could not read image: {image}")
    elif isinstance(image, np.ndarray):
        bgr = image
    else:
        bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    with _model_lock:
        results = list(yolo.predict(source=bgr, save=False, stream=False, verbose=False))
    result = results[0]

    obbs = result.obb
    if obbs is None:  # only a non-OBB (axis-aligned) YOLO model leaves this unset
        raise RuntimeError("YOLO model returned no oriented boxes; expected the draw2 OBB model")
    corners = obbs.xyxyxyxyn
    # Box height in pixels: the longer side of the oriented box (cards are portrait).
    heights = [float(v) for v in obbs.xywhr[:, 2:4].max(dim=1).values.cpu()] if len(corners) else []
    n_boxes = len(corners)
    log.info(f"[detect] YOLO found {n_boxes} bounding box(es) in {bgr.shape[1]}x{bgr.shape[0]} image")
    if n_boxes == 0:
        log.warning("[detect] NO CARDS DETECTED — YOLO found no card regions. Possible causes: card not visible, bad angle, low contrast, or card not in training set.")

    annotated = bgr.copy()
    cards: list[Card] = []

    # Every box is classified. draw2's contour/rotation check is not used as a gate:
    # it found no orientation for about half the boxes, which were then dropped.
    # _classify_rotations handles boxes the warp leaves sideways or upside down.
    rois: list[np.ndarray] = []
    box_pts: list[np.ndarray] = []
    box_corners: list[np.ndarray] = []
    for boxe in corners:
        boxe_pts = np.array([
            [b[0] * bgr.shape[1], b[1] * bgr.shape[0]] for b in boxe.cpu()
        ], dtype=np.float32)
        box_corners.append(boxe_pts)
        box_pts.append(boxe_pts.astype(np.intp))
        roi = _warp(bgr, boxe_pts)
        if heights[len(rois)] < SMALL_BOX_PX and SMALL_BOX_BLUR > 0:
            roi = cv2.GaussianBlur(roi, (0, 0), SMALL_BOX_BLUR)
        rois.append(roi)

    # A card whose art hash is a sure match is done; the classifier gets only the others.
    classified = _match_arts(bgr, box_corners, rois, models.get("art_index"))
    rest = [i for i, c in enumerate(classified) if c is None]
    if rest:
        px = [heights[i] for i in rest]
        with _model_lock:
            rotated = _classify_rotations([rois[i] for i in rest], classifier, top_k, px)
            for i, c in zip(rest, _retry_crops(bgr, [box_corners[i] for i in rest], rotated, classifier, top_k, px)):
                classified[i] = c
    log.info(f"[detect] {n_boxes - len(rest)}/{n_boxes} box(es) named by their art, {len(rest)} classified")

    for nbox, (obb, pts, (preds, card_roi)) in enumerate(zip(box_pts, box_corners, filter(None, classified))):
        top = preds[0]
        name, card_id, image_id = resolve_label(top["label"])
        conf = top["score"] * 100

        log.info(f"[detect] box {nbox+1}: top-1='{name}' id={card_id} image={image_id} conf={conf:.1f}%")
        for j, p in enumerate(preds[:5]):
            pname = parse_label(p["label"])[0]
            log.info(f"[detect]   top-{j+1}: '{pname}' {p['score']*100:.1f}%")

        color = (50, 220, 50) if conf >= resolve_floor(MIN_RESOLVE_CONF, heights[nbox]) else (50, 180, 255) if conf > 3 else (100, 100, 200)
        cv2.drawContours(annotated, [obb], 0, color, 2)
        xy = obb[0]
        cv2.putText(annotated, f"{name[:28]} {conf:.0f}%",
                    (max(xy[0], 0), max(xy[1] - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cards.append({
            "box": nbox + 1,
            "name": name,
            "card_id": card_id,
            "image_id": image_id,
            "conf": conf,
            "top_k": _top_k(preds),
            "crop": cv2.cvtColor(card_roi, cv2.COLOR_BGR2RGB),
            "box_px": heights[nbox],
            "corners": [(float(x), float(y)) for x, y in pts],
        })

    return {
        "image": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        "cards": cards,
    }


def _match_arts(bgr: np.ndarray, corners: list[np.ndarray], rois: list[np.ndarray],
                index: art_hash.ArtIndex | None) -> list[tuple[list[Prediction], np.ndarray] | None]:
    """
    (its one prediction, upright BGR crop) per box whose art hash is a sure match, None for the others.

    The score is the share of equal hash bits: 0.75 or more for every match (art_hash.MAX_DIST), so
    always over the resolve floor, like a confident classifier answer. There are no runners-up:
    a match is only sure when no other card's art comes close.
    """
    import cv2

    if index is None or not corners:
        return [None] * len(corners)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out: list[tuple[list[Prediction], np.ndarray] | None] = []
    for pts, roi in zip(corners, rois):
        hit = art_hash.match(gray, pts, index)
        out.append(hit and ([{"label": hit.label, "score": hit.score}], _rotate(roi, hit.rotation)))
    return out


def _warp(bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The 224x224 BGR crop of a box (corners as YOLO orders them, in pixels)."""
    import cv2

    M = cv2.getPerspectiveTransform(corners, _CROP_OUT)
    return cv2.warpPerspective(bgr, M, (_CROP_SIZE, _CROP_SIZE))

def _rotate(roi: np.ndarray, rotation: int | None) -> np.ndarray:
    import cv2

    return roi if rotation is None else cv2.rotate(roi, rotation)

def retry_crop(bgr: np.ndarray, corners: np.ndarray, rotation: int | None = None,
               shrink: float | None = None) -> np.ndarray:
    """
    The crop retry's 224x224 BGR crop of one box: the box (YOLO corners, in pixels) shrunk
    about its centre by `shrink` (CROP_RETRY_SHRINK) of its size, then turned by `rotation`
    (a cv2.ROTATE_* code, None = as warped) like the box's chosen crop.

    It is not blurred like a small box's first crop: on the bench a blurred re-crop let
    wrong cards through.
    """
    shrink = CROP_RETRY_SHRINK if shrink is None else min(max(shrink, 0.0), 0.4)
    centre = corners.mean(axis=0, keepdims=True)
    return _rotate(_warp(bgr, (centre + (corners - centre) * (1 - shrink)).astype(np.float32)), rotation)

def _retry_crops(bgr: np.ndarray, corners: list[np.ndarray],
                 classified: list[tuple[list[Prediction], np.ndarray, int | None]],
                 classifier: Classifier, top_k: int,
                 box_px: list[float] | None = None) -> list[tuple[list[Prediction], np.ndarray]]:
    """
    The crop retry: (top-k predictions, chosen BGR crop) per box, in input order.

    Boxes whose top-1 conf (0-100) is under CROP_RETRY_CONF (resolve_floor of it for a small
    box, and never over the box's resolve floor) get one retry_crop, all in one batch: at most CROP_RETRY_MAX of them, the most
    confident first (the ones a retry can still lift over their floor). The retry crop
    replaces the box's crop only when its top-1 is more confident and reaches
    CROP_RETRY_ACCEPT. Call it under _model_lock.
    """
    best = [(preds, roi) for preds, roi, _ in classified]
    if CROP_RETRY_MAX <= 0:
        return best

    def px(i: int) -> float | None:
        return box_px[i] if box_px else None

    def floor(i: int) -> float:
        return min(resolve_floor(CROP_RETRY_CONF, px(i)), resolve_floor(MIN_RESOLVE_CONF, px(i)))

    retry = [i for i, (preds, _) in enumerate(best) if preds[0]["score"] * 100 < floor(i)]
    retry = sorted(retry, key=lambda i: -best[i][0][0]["score"])[:CROP_RETRY_MAX]
    if not retry:
        return best
    crops = [retry_crop(bgr, corners[i], classified[i][2]) for i in retry]
    preds = _classify_batch([_to_pil(c) for c in crops], classifier, top_k)
    improved = 0
    for i, crop, p in zip(retry, crops, preds):
        conf = p[0]["score"] * 100
        if conf > best[i][0][0]["score"] * 100 and conf >= CROP_RETRY_ACCEPT:
            best[i] = (p, crop)
            improved += 1
    log.info(f"[detect] crop retry: {len(retry)}/{len(best)} box(es) under {CROP_RETRY_CONF:g} (small boxes lower) re-cropped, {improved} improved")
    return best

def _to_pil(roi: np.ndarray) -> PILImage.Image:
    import cv2
    from PIL import Image as PILImage

    return PILImage.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))

def _classify_rotations(rois: list[np.ndarray], classifier: Classifier,
                        top_k: int, box_px: list[float] | None = None) -> list[tuple[list[Prediction], np.ndarray, int | None]]:
    """
    (top-k predictions, chosen BGR crop, its cv2 rotation code or None) per roi, in input order.

    Each roi is classified as warped (rotation 0). Only rois whose top-1 confidence
    (0-100) is under ROTATION_RETRY_CONF (resolve_floor of it for a small box, given
    box_px) are classified again at 90/180/270 degrees; the most confident of the four
    orientations wins. Call it under _model_lock.
    """
    import cv2

    best: list[tuple[list[Prediction], np.ndarray, int | None]] = [
        (p, r, None) for p, r in zip(_classify_batch([_to_pil(r) for r in rois], classifier, top_k), rois)]
    # A small box's retry floor is lowered like its resolve floor: one already resolved isn't retried.
    def floor(i: int) -> float:
        return resolve_floor(ROTATION_RETRY_CONF, box_px[i] if box_px else None)

    retry = [i for i, (preds, _, _) in enumerate(best) if preds[0]["score"] * 100 < floor(i)]
    if not retry:
        return best
    rotated = [cv2.rotate(rois[i], r) for i in retry for r in _RETRY_ROTATIONS]
    rotated_preds = _classify_batch([_to_pil(r) for r in rotated], classifier, top_k)
    for j, i in enumerate(retry):
        for k in range(len(_RETRY_ROTATIONS)):
            n = j * len(_RETRY_ROTATIONS) + k
            if rotated_preds[n][0]["score"] > best[i][0][0]["score"]:
                best[i] = (rotated_preds[n], rotated[n], _RETRY_ROTATIONS[k])
    log.info(f"[detect] {len(retry)}/{len(rois)} box(es) under their retry floor ({ROTATION_RETRY_CONF:g}, small boxes lower) retried at 90/180/270")
    return best


def classify_crops(crops: list[np.ndarray], top_k: int = 5, min_conf: float = 3.0) -> list[CardMatch]:
    """
    Classify pre-cropped card images directly, bypassing YOLO.

    Each crop is a BGR numpy array of any size — it will be resized to 224×224.
    Crops whose art hash is a sure match are done; the others are classified in batches. Returns one dict per crop, in input
    order, skipping crops whose confidence is below min_conf.
    """
    import cv2
    from PIL import Image as PILImage

    models = _loaded()
    art_index = models.get("art_index")
    all_preds: list[list[Prediction]] = [[] for _ in crops]
    if art_index is not None:
        for i, crop in enumerate(crops):
            h, w = crop.shape[:2]
            whole = np.array([[w, h], [w, 0], [0, 0], [0, h]], dtype=np.float32)
            hit = art_hash.match(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), whole, art_index)
            if hit:
                all_preds[i] = [{"label": hit.label, "score": hit.score}]
    rest = [i for i, preds in enumerate(all_preds) if not preds]
    images = [
        PILImage.fromarray(cv2.cvtColor(cv2.resize(crops[i], (224, 224)), cv2.COLOR_BGR2RGB))
        for i in rest
    ]
    log.info(f"[classify_crop] {len(crops) - len(rest)}/{len(crops)} crop(s) named by their art, {len(rest)} classified")
    results: list[CardMatch] = []
    with _model_lock:
        for i, preds in zip(rest, _classify_batch(images, models["classifier"], top_k)):
            all_preds[i] = preds

    for index, preds in enumerate(all_preds):
        top = preds[0]
        conf = top["score"] * 100
        if conf < min_conf:
            continue
        name, card_id, image_id = resolve_label(top["label"])
        log.info(f"[classify_crop] '{name}' id={card_id} image={image_id} conf={conf:.1f}%")
        results.append({
            "name": name,
            "card_id": card_id,
            "image_id": image_id,
            "conf": conf,
            "top_k": _top_k(preds),
            "index": index,
        })

    return results


def keep_best(seen: dict[str, Card], cards: list[Card]) -> None:
    """Merge one frame's cards into seen, keeping the highest-confidence sighting per card name."""
    for card in cards:
        key = card["name"]
        if key not in seen or card["conf"] > seen[key]["conf"]:
            seen[key] = card


def _summary(card: Card) -> CardSummary:
    return {"name": card["name"], "conf": card["conf"], "top_k": card["top_k"]}


def detect_youtube(url: str, top_k: int = 5, frame_step: int = DEFAULT_FRAME_STEP,
                   on_progress: Callable[[float, list[CardSummary]], None] | None = None,
                   ) -> list[CardSummary]:
    """
    Download a YouTube video and detect cards across all frames.

    Args:
        url:         YouTube URL
        top_k:       candidate predictions per card
        frame_step:  process every Nth frame
        on_progress: optional callback(progress: float, cards: list) called each processed frame

    Returns:
        List of unique cards sorted by confidence (highest first).
        Each dict has: name, conf, top_k.
    """
    import tempfile

    # A private directory (not a pre-created file: yt-dlp skips the download when
    # the target already exists). It also collects yt-dlp's per-format part files
    # and is removed whether or not the download succeeds.
    with tempfile.TemporaryDirectory(prefix="ygo-yt-") as tmp_dir:
        tmp = os.path.join(tmp_dir, "video.mp4")
        video.download_youtube(url, tmp)
        if not os.path.exists(tmp):
            raise RuntimeError("yt-dlp produced no output")

        seen: dict[str, Card] = {}
        for frame_idx, total, frame in video.sampled_frames(tmp, frame_step):
            keep_best(seen, detect(frame, top_k=top_k)["cards"])
            if on_progress:
                on_progress(min(frame_idx / total, 1.0), [_summary(c) for c in seen.values()])

    return sorted((_summary(c) for c in seen.values()), key=lambda c: -c["conf"])


def _classify_batch(images: Sequence[PILImage.Image], classifier: Classifier,
                    top_k: int) -> list[list[Prediction]]:
    """Top-k predictions for each image, in input order, CLASSIFY_BATCH_SIZE images per forward pass."""
    preds: list[list[Prediction]] = []
    for start in range(0, len(images), CLASSIFY_BATCH_SIZE):
        chunk = list(images[start:start + CLASSIFY_BATCH_SIZE])
        if isinstance(classifier, dict):
            preds.extend(_classify_index(chunk, classifier, top_k))
        else:
            # list input -> one list of {"label", "score"} dicts per image, batched forward passes
            for image_preds in classifier(chunk, top_k=top_k, batch_size=len(chunk)):
                preds.append([{"label": str(p["label"]), "score": float(p["score"])} for p in image_preds])
    return preds


def _classify_index(images: list[PILImage.Image], classifier: _IndexClassifier,
                    top_k: int) -> list[list[Prediction]]:
    """Nearest-neighbour lookup: one encoder pass and one similarity matmul for the batch."""
    import torch

    embeddings = classifier["embeddings"]
    labels = classifier["labels"]

    inputs = classifier["processor"](images=images, return_tensors="pt").to(classifier["device"])
    with torch.no_grad():
        out = classifier["encoder"](**inputs)
        query = out.last_hidden_state[:, 0, :].cpu().float().numpy()
    query /= np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-8)

    # (n_images, n_index) cosine scores; each row ranked independently
    all_scores = query @ embeddings.T
    preds: list[list[Prediction]] = []
    for scores in all_scores:
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        preds.append([{"label": labels[i], "score": float(scores[i])} for i in top_idx])
    return preds
