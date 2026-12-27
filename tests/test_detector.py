# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Unit tests for detector.py that need no model weights.

The classifier is replaced by small stubs: a processor that turns each image into
a tensor, an encoder whose CLS token is the per-channel mean colour, and a tiny
embedding matrix. That is enough to check label parsing, the public info()
contract and that batched classification ranks exactly like one crop at a time.
"""

import numpy as np
import pytest
import torch
from PIL import Image

import detector
import video


# --- stubs -----------------------------------------------------------------

class _Batch(dict):
    def to(self, device):
        return self


class StubProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        self.calls.append(len(images))
        arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in images])  # N,H,W,3
        return _Batch(pixel_values=torch.from_numpy(arr).permute(0, 3, 1, 2))


class _Out:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


class StubEncoder:
    """CLS embedding = mean RGB of the image, so solid colours embed as their colour."""

    def __init__(self):
        self.calls = []

    def __call__(self, pixel_values):
        self.calls.append(pixel_values.shape[0])
        cls = pixel_values.mean(dim=(2, 3))  # N,3
        return _Out(cls.unsqueeze(1))  # N,1,3


LABELS = ["Red-Card-100", "Green-Card-200", "Blue-Card-300", "Grey-Card-400", "Orange-Card-500"]
EMBED = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 0.5, 0.0],
], dtype=np.float32)
EMBED /= np.linalg.norm(EMBED, axis=1, keepdims=True)

COLOURS = [(250, 10, 10), (10, 240, 20), (5, 5, 250), (128, 128, 128), (255, 130, 0), (200, 40, 60)]


def _index_classifier():
    return {
        "type": "index",
        "embeddings": EMBED,
        "labels": LABELS,
        "names": [detector.parse_label(lbl)[0] for lbl in LABELS],
        "processor": StubProcessor(),
        "encoder": StubEncoder(),
        "device": "cpu",
    }


def _solid(rgb, size=8):
    return Image.new("RGB", (size, size), rgb)


def _reference_top1(rgb):
    q = np.array(rgb, dtype=np.float32) / 255.0
    q /= np.linalg.norm(q)
    return LABELS[int(np.argmax(EMBED @ q))]


@pytest.fixture()
def index_models(monkeypatch):
    clf = _index_classifier()
    monkeypatch.setattr(detector, "_models", {"yolo": None, "classifier": clf, "configs": {}, "device": "cpu"})
    return clf


# --- parse_label -------------------------------------------------------------

@pytest.mark.parametrize("label, expected", [
    ("Blue-Eyes-White-Dragon-89631139", ("Blue Eyes White Dragon", 89631139)),
    ("Pot-of-Greed-55144522", ("Pot of Greed", 55144522)),
    ("Kuriboh-40640057", ("Kuriboh", 40640057)),
    ("Dark-Magician", ("Dark Magician", None)),
    ("Kuriboh", ("Kuriboh", None)),
    ("12345", ("", 12345)),
    ("Card-v2", ("Card v2", None)),
    ("Card--7", ("Card ", 7)),
    ("", ("", None)),
])
def test_parse_label(label, expected):
    assert detector.parse_label(label) == expected


def test_parse_label_decodes_html_entities():
    assert detector.parse_label("The-Fallen-&amp;-The-Virtuous-93437091") == ("The Fallen & The Virtuous", 93437091)
    assert detector.parse_label("Maxx-&quot;C&quot;-23434538") == ('Maxx "C"', 23434538)
    assert detector.resolve_label("The-Fallen-&amp;-The-Virtuous-93437091")[0] == "The Fallen & The Virtuous"


def test_parse_label_negative_suffix_is_not_an_id():
    # a suffix that mixes letters and digits is part of the name, not an id
    assert detector.parse_label("Card-x5") == ("Card x5", None)


# --- info() / using_index() ---------------------------------------------------

@pytest.mark.parametrize("using, models, classifier, loaded", [
    (True, None, "ygo101-index", False),
    (False, None, "HichTala/draw2", False),
    (True, {"yolo": None}, "ygo101-index", True),
    (False, {"yolo": None}, "HichTala/draw2", True),
])
def test_info_reflects_module_state(monkeypatch, using, models, classifier, loaded):
    monkeypatch.setattr(detector, "_USING_INDEX", using)
    monkeypatch.setattr(detector, "_models", models)
    monkeypatch.setattr(detector, "_id_map", None)
    assert detector.using_index() is using
    assert detector.info() == {"classifier": classifier, "models_loaded": loaded, "id_map_entries": 0,
                               "art_index_entries": 0}


# --- batched index classification -------------------------------------------

def test_index_batch_matches_per_crop_loop():
    images = [_solid(c) for c in COLOURS]
    clf = _index_classifier()

    one_by_one = [detector._classify_batch([im], clf, top_k=3)[0] for im in images]
    batched = detector._classify_batch(images, clf, top_k=3)

    assert len(batched) == len(images)
    for single, multi in zip(one_by_one, batched):
        assert [p["label"] for p in single] == [p["label"] for p in multi]
        np.testing.assert_allclose([p["score"] for p in single], [p["score"] for p in multi], rtol=1e-5)


def test_index_batch_top1_matches_brute_force():
    preds = detector._classify_batch([_solid(c) for c in COLOURS], _index_classifier(), top_k=2)
    assert [p[0]["label"] for p in preds] == [_reference_top1(c) for c in COLOURS]
    for p in preds:
        assert len(p) == 2
        assert p[0]["score"] >= p[1]["score"]


def test_index_batch_uses_one_forward_pass_per_chunk(monkeypatch):
    clf = _index_classifier()
    detector._classify_batch([_solid(c) for c in COLOURS], clf, top_k=1)
    assert clf["encoder"].calls == [len(COLOURS)]

    monkeypatch.setattr(detector, "CLASSIFY_BATCH_SIZE", 4)
    clf = _index_classifier()
    preds = detector._classify_batch([_solid(c) for c in COLOURS], clf, top_k=1)
    assert clf["encoder"].calls == [4, 2]
    assert clf["processor"].calls == [4, 2]
    assert [p[0]["label"] for p in preds] == [_reference_top1(c) for c in COLOURS]


def test_classify_batch_empty_input_runs_no_model():
    clf = _index_classifier()
    assert detector._classify_batch([], clf, top_k=3) == []
    assert clf["encoder"].calls == []


# --- pipeline (HichTala/draw2) path -----------------------------------------

class StubPipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, images, *, top_k, batch_size):
        assert isinstance(images, list)
        self.calls.append((len(images), batch_size))
        out = []
        for im in images:
            r, g, b = im.getpixel((0, 0))
            out.append([
                {"label": f"Card-{r}", "score": 0.9},
                {"label": f"Other-{g}", "score": 0.1},
            ][:top_k])
        return out


def test_pipeline_gets_list_input_and_keeps_order():
    pipe = StubPipeline()
    images = [_solid(c) for c in COLOURS]
    preds = detector._classify_batch(images, pipe, top_k=2)
    assert pipe.calls == [(len(images), len(images))]
    assert [p[0]["label"] for p in preds] == [f"Card-{c[0]}" for c in COLOURS]

    singles = [detector._classify_batch([im], StubPipeline(), top_k=2)[0] for im in images]
    assert singles == preds


# --- classify_crops ------------------------------------------------------------

def test_classify_crops_batched_matches_per_crop(index_models):
    # BGR crops of assorted sizes; classify_crops resizes and converts to RGB
    crops = [np.full((30 + i * 7, 20 + i * 5, 3), c[::-1], dtype=np.uint8) for i, c in enumerate(COLOURS)]

    batched = detector.classify_crops(crops, top_k=2, min_conf=0.0)
    singles = [detector.classify_crops([crop], top_k=2, min_conf=0.0)[0] for crop in crops]

    assert [c["name"] for c in batched] == [c["name"] for c in singles]
    assert [c["card_id"] for c in batched] == [c["card_id"] for c in singles]
    np.testing.assert_allclose([c["conf"] for c in batched], [c["conf"] for c in singles], rtol=1e-5)
    assert [c["name"] for c in batched] == [detector.parse_label(_reference_top1(c))[0] for c in COLOURS]
    assert batched[0]["top_k"][0] == {"name": "Red Card", "conf": batched[0]["conf"]}
    assert set(batched[0]) == {"name", "card_id", "image_id", "conf", "top_k", "index"}
    assert [c["index"] for c in batched] == list(range(len(COLOURS)))


def test_classify_crops_drops_low_confidence(index_models):
    crops = [np.full((10, 10, 3), c[::-1], dtype=np.uint8) for c in COLOURS]
    everything = detector.classify_crops(crops, top_k=1, min_conf=0.0)
    cut = sorted(c["conf"] for c in everything)[2]
    kept = detector.classify_crops(crops, top_k=1, min_conf=cut)
    assert [c["name"] for c in kept] == [c["name"] for c in everything if c["conf"] >= cut]
    # index still names each kept match's crop after the low ones are dropped
    assert [c["index"] for c in kept] == [i for i, c in enumerate(everything) if c["conf"] >= cut]


# --- video frame sampling ------------------------------------------------------

class StubCapture:
    def __init__(self, n_frames):
        self.n = n_frames
        self.pos = -1
        self.retrieved = []
        self.released = False

    def get(self, prop):
        return float(self.n)

    def grab(self):
        self.pos += 1
        return self.pos < self.n

    def retrieve(self):
        self.retrieved.append(self.pos)
        return True, np.full((2, 2, 3), self.pos, dtype=np.uint8)

    def release(self):
        self.released = True


def test_sampled_frames_only_decodes_sampled_frames(monkeypatch):
    import cv2

    cap = StubCapture(10)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: cap)
    frames = list(video.sampled_frames("video.mp4", frame_step=3))

    assert [idx for idx, _, _ in frames] == [0, 3, 6, 9]
    assert cap.retrieved == [0, 3, 6, 9]
    assert all(total == 10 for _, total, _ in frames)
    assert [int(f[0, 0, 0]) for _, _, f in frames] == [0, 3, 6, 9]
    assert cap.released


def _card(name, conf):
    return {"box": 1, "name": name, "card_id": None, "conf": conf, "top_k": [], "crop": None}


def test_keep_best_keeps_highest_confidence_per_name():
    seen = {}
    detector.keep_best(seen, [_card("A", 10.0), _card("B", 5.0)])
    detector.keep_best(seen, [_card("A", 30.0), _card("B", 1.0)])
    detector.keep_best(seen, [_card("A", 20.0)])
    assert {k: v["conf"] for k, v in seen.items()} == {"A": 30.0, "B": 5.0}


def test_download_youtube_uses_bounded_options(monkeypatch):
    import sys
    import types

    calls = []

    class FakeYDL:
        def __init__(self, opts):
            calls.append(opts)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, urls):
            calls.append(urls)

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    video.download_youtube("https://youtu.be/x", "/tmp/out.mp4")
    opts, urls = calls
    assert urls == ["https://youtu.be/x"]
    assert opts["outtmpl"] == "/tmp/out.mp4" and opts["socket_timeout"] == 30
    assert opts["match_filter"]({"duration": video.MAX_VIDEO_SECONDS + 1}) == "Video too long"
    assert opts["match_filter"]({"duration": 1}) is None
    assert "vcodec!^=av01" in opts["format"]


def test_detect_youtube_merges_frames_and_reports_progress(monkeypatch):
    import cv2

    def fake_download(_url, out):
        open(out, "wb").close()

    confs = iter([10.0, 40.0, 20.0, 30.0])
    monkeypatch.setattr(video, "download_youtube", fake_download)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: StubCapture(4))
    monkeypatch.setattr(detector, "detect",
                        lambda frame, top_k=5: {"image": None, "cards": [_card("A" if int(frame[0, 0, 0]) % 2 == 0 else "B", next(confs))]})
    progress = []
    out = detector.detect_youtube("https://youtu.be/x", frame_step=1,
                                  on_progress=lambda p, cards: progress.append((p, len(cards))))
    assert [(c["name"], c["conf"]) for c in out] == [("B", 40.0), ("A", 20.0)]
    assert set(out[0]) == {"name", "conf", "top_k"}
    assert progress == [(0.0, 1), (0.25, 2), (0.5, 2), (0.75, 2)]


def test_too_long_filter():
    assert video.too_long({"duration": 3601}) == "Video too long"
    assert video.too_long({"duration": 3600}) is None
    assert video.too_long({}) is None
    assert video.too_long({"duration": None}) is None


# --- shared-model thread safety ---------------------------------------------------
# The YOLO predictor and the ViT classifier are one shared instance each and are not
# thread-safe; the API calls detect()/classify_crops() from many threads at once.

class _OverlapProbe:
    """Records the most calls ever in flight at once; sleeps so overlaps can happen."""

    def __init__(self):
        import threading
        self._guard = threading.Lock()
        self.active = 0
        self.max_active = 0

    def enter(self):
        import time
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self._guard:
            self.active -= 1


def _run_threads(fn, n=8):
    import threading
    errors = []

    def wrapped():
        try:
            fn()
        except Exception as e:  # surfaced via the assert below
            errors.append(e)

    threads = [threading.Thread(target=wrapped) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_classify_crops_never_runs_the_encoder_concurrently(index_models):
    probe = _OverlapProbe()
    encoder = index_models["encoder"]

    def guarded(pixel_values):
        probe.enter()
        return StubEncoder.__call__(encoder, pixel_values)

    index_models["encoder"] = guarded
    crop = np.full((10, 10, 3), COLOURS[0][::-1], dtype=np.uint8)
    _run_threads(lambda: detector.classify_crops([crop], top_k=1, min_conf=0.0))
    assert probe.max_active == 1


def test_detect_never_runs_yolo_concurrently(monkeypatch):
    import sys
    import types

    probe = _OverlapProbe()

    class _Obb:
        xyxyxyxyn: list = []
        xywhr: list = []

    class _Result:
        obb = _Obb()

    class StubYolo:
        def predict(self, **kwargs):
            probe.enter()
            return [_Result()]

    draw = types.ModuleType("draw")
    draw.utils = types.ModuleType("draw.utils")
    monkeypatch.setitem(sys.modules, "draw", draw)
    monkeypatch.setitem(sys.modules, "draw.utils", draw.utils)
    monkeypatch.setattr(detector, "_models", {
        "yolo": StubYolo(), "classifier": _index_classifier(), "configs": {}, "device": "cpu",
    })

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    _run_threads(lambda: detector.detect(image))
    assert probe.max_active == 1


def test_concurrent_first_load_loads_models_once(monkeypatch):
    probe = _OverlapProbe()
    calls = []

    def fake_load_models():
        probe.enter()
        calls.append(1)
        detector._models = {"yolo": None, "classifier": None, "configs": {}, "device": "cpu"}

    monkeypatch.setattr(detector, "_models", None)
    monkeypatch.setattr(detector, "_load_models", fake_load_models)
    _run_threads(detector.load)
    assert len(calls) == 1


# --- detect(): every box classified, rotation retry ---------------------------
# The stub YOLO returns full-image boxes; the stub classifier reads the colour of
# the crop's top-left quadrant, so each rotation of a four-colour image gives a
# different label and confidence.

QUADRANT_SCORES = {(255, 0, 0): 0.05, (0, 255, 0): 0.60, (0, 0, 255): 0.30, (255, 255, 0): 0.10}


def _quadrant_image(tl, tr, br, bl, size=64):
    """RGB image with the given colour in each quadrant (clockwise from top-left), as BGR."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    h = size // 2
    img[:h, :h], img[:h, h:], img[h:, h:], img[h:, :h] = tl, tr, br, bl
    return img[:, :, ::-1].copy()


class QuadrantPipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, images, *, top_k, batch_size):
        self.calls.append(len(images))
        out = []
        for im in images:
            rgb = im.getpixel((20, 20))
            score = QUADRANT_SCORES.get(rgb, 0.0)
            out.append([{"label": f"Card-{rgb[0]}-{rgb[1]}-{rgb[2]}-{100 + len(self.calls)}", "score": score},
                        {"label": "Other-1", "score": 0.01}][:top_k])
        return out


@pytest.fixture()
def stub_detect(monkeypatch):
    """detect() wired to a YOLO stub with n full-image boxes and QuadrantPipeline."""
    import sys
    import types

    def setup(n_boxes):
        full = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])

        class _Obb:
            xyxyxyxyn = [full] * n_boxes
            xywhr = torch.zeros((n_boxes, 5))

        class _Result:
            obb = _Obb()

        class StubYolo:
            def predict(self, **kwargs):
                return [_Result()]

        # draw2's rotation check would find nothing for any of these boxes.
        draw = types.ModuleType("draw")
        draw.utils = types.ModuleType("draw.utils")
        draw.utils.extract_contours = lambda *a, **k: ()
        draw.utils.get_rotation = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "draw", draw)
        monkeypatch.setitem(sys.modules, "draw.utils", draw.utils)
        pipe = QuadrantPipeline()
        monkeypatch.setattr(detector, "_models", {
            "yolo": StubYolo(), "classifier": pipe, "configs": {}, "device": "cpu",
        })
        return pipe

    return setup


def test_detect_classifies_every_box_when_rotation_is_unknown(stub_detect):
    stub_detect(3)
    # top-left green: conf 60 at rotation 0
    image = _quadrant_image((0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0))
    cards = detector.detect(image)["cards"]
    assert [c["box"] for c in cards] == [1, 2, 3]
    assert all(c["name"].startswith("Card 0 255 0") for c in cards)


def test_detect_returns_each_box_corners_in_image_pixels(stub_detect):
    stub_detect(2)
    image = np.zeros((48, 80, 3), dtype=np.uint8)  # not square: x and y must not swap
    h, w = image.shape[:2]
    cards = detector.detect(image)["cards"]
    # The stub's normalised full-image box, scaled by the input's width and height.
    assert all(c["corners"] == [(w, h), (w, 0.0), (0.0, 0.0), (0.0, h)] for c in cards)


def test_detect_skips_other_rotations_when_rotation_0_is_confident(stub_detect):
    pipe = stub_detect(2)
    image = _quadrant_image((0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0))
    cards = detector.detect(image)["cards"]
    assert pipe.calls == [2]  # one pass, rotation 0 only
    assert [round(c["conf"]) for c in cards] == [60, 60]


def test_detect_retries_rotations_below_threshold_and_keeps_best(stub_detect):
    pipe = stub_detect(2)
    # rotation 0 sees red (conf 5 < 15); rotating 90 clockwise brings the
    # bottom-left quadrant (green, conf 60) to the top-left.
    image = _quadrant_image((255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 0))
    cards = detector.detect(image)["cards"]
    assert pipe.calls == [2, 6]  # rotation 0 for both, then 3 rotations each
    assert [round(c["conf"]) for c in cards] == [60, 60]
    assert all(c["name"].startswith("Card 0 255 0") for c in cards)
    # the returned crop is the winning orientation (RGB): green top-left
    assert tuple(cards[0]["crop"][20, 20]) == (0, 255, 0)


def test_detect_keeps_rotation_0_when_no_rotation_beats_it(stub_detect, monkeypatch):
    monkeypatch.setattr(detector, "ROTATION_RETRY_CONF", 99.0)
    pipe = stub_detect(1)
    image = _quadrant_image((0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0))
    cards = detector.detect(image)["cards"]
    assert pipe.calls == [1, 3]
    assert round(cards[0]["conf"]) == 60
    assert tuple(cards[0]["crop"][20, 20]) == (0, 255, 0)


@pytest.mark.parametrize("box_px, floor", [
    (None, 15.0), (200.0, 15.0), (90.0, 15.0), (89.9, 6.0), (60.0, 6.0), (55.0, 6.0), (54.9, 15.0), (0.0, 15.0),
])
def test_resolve_floor_is_lower_only_for_small_boxes(box_px, floor):
    assert detector.resolve_floor(15.0, box_px) == pytest.approx(floor)


def test_is_resolved_uses_the_small_box_floor():
    assert detector.is_resolved(123, 7.0, 15.0, box_px=64.0)
    assert not detector.is_resolved(123, 7.0, 15.0, box_px=120.0)
    assert not detector.is_resolved(123, 7.0, 15.0)
    assert not detector.is_resolved(None, 99.0, 15.0, box_px=64.0)
    # A caller's stricter floor stays proportional for small boxes.
    assert not detector.is_resolved(123, 10.0, 30.0, box_px=64.0)


# --- detect(): crop retry -------------------------------------------------------
# A box still under CROP_RETRY_CONF after the rotation retry is cropped once more,
# shrunk (retry_crop), and classified again; the new crop wins only when it is more
# confident and reaches the accept floor.

RED = (255, 0, 0)
GREEN = (0, 255, 0)


def _solid_bgr(rgb, size=224):
    return np.full((size, size, 3), rgb[::-1], dtype=np.uint8)


def test_retry_crop_trims_the_box_and_turns_like_the_chosen_crop():
    # A white card with a 6 px grey frame inside the YOLO box (the box takes in the table).
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    image[100:200, 100:200] = 128
    image[106:194, 106:194] = 255
    corners = np.array([[200, 200], [200, 100], [100, 100], [100, 200]], dtype=np.float32)
    assert detector._warp(image, corners)[4, 4].max() == 128
    crop = detector.retry_crop(image, corners, shrink=0.12)
    assert crop.shape == (224, 224, 3)
    assert crop[4, 4].min() == 255  # the frame is trimmed off
    quad = _quadrant_image(RED, GREEN, (0, 0, 255), (255, 255, 0), size=200)
    plain = detector.retry_crop(quad, corners)
    turned = detector.retry_crop(quad, corners, rotation=1)  # cv2.ROTATE_180
    assert tuple(turned[20, 20]) == tuple(plain[-21, -21])


def _retry_returning(colour):
    return lambda bgr, corners, rotation=None, shrink=None: _solid_bgr(colour)


def test_detect_crop_retry_keeps_the_more_confident_crop(stub_detect, monkeypatch):
    pipe = stub_detect(2)
    rotations = []
    monkeypatch.setattr(detector, "retry_crop",
                        lambda bgr, corners, rotation=None: (rotations.append(rotation), _solid_bgr(GREEN))[1])
    cards = detector.detect(_solid_bgr(RED, 64))["cards"]
    # rotation 0, 3 rotations each, then one crop retry batch of one crop each
    assert pipe.calls == [2, 6, 2]
    assert [round(c["conf"]) for c in cards] == [60, 60]
    assert all(c["name"].startswith("Card 0 255 0") for c in cards)
    assert tuple(cards[0]["crop"][20, 20]) == GREEN
    assert rotations == [None, None]  # no rotation beat rotation 0


def test_detect_crop_retry_keeps_the_original_when_the_retry_is_not_better(stub_detect, monkeypatch):
    pipe = stub_detect(1)
    monkeypatch.setattr(detector, "retry_crop", _retry_returning((9, 9, 9)))  # scores 0
    cards = detector.detect(_solid_bgr(RED, 64))["cards"]
    assert pipe.calls == [1, 3, 1]
    assert round(cards[0]["conf"]) == 5
    assert tuple(cards[0]["crop"][20, 20]) == RED


def test_detect_crop_retry_skips_confident_boxes_and_can_be_turned_off(stub_detect, monkeypatch):
    pipe = stub_detect(2)
    monkeypatch.setattr(detector, "retry_crop", _retry_returning(GREEN))
    detector.detect(_solid_bgr(GREEN, 64))
    assert pipe.calls == [2]  # conf 60: neither retry runs
    monkeypatch.setattr(detector, "CROP_RETRY_MAX", 0)
    pipe.calls.clear()
    cards = detector.detect(_solid_bgr(RED, 64))["cards"]
    assert pipe.calls == [2, 6]
    assert [round(c["conf"]) for c in cards] == [5, 5]


def _preds(score, label="Card-1"):
    return [{"label": label, "score": score}]


class _FixedPipeline:
    """Every image scores `score` as "Better-9"; records the batch sizes."""

    def __init__(self, score=0.5):
        self.score = score
        self.calls = []

    def __call__(self, images, *, top_k, batch_size):
        self.calls.append(len(images))
        return [[{"label": "Better-9", "score": self.score}] for _ in images]


def _run_retry(scores, box_px=None, pipe=None):
    pipe = pipe or _FixedPipeline()
    roi = _solid_bgr(RED)
    corners = [np.array([[10, 10], [10, 0], [0, 0], [0, 10]], np.float32)] * len(scores)
    classified = [(_preds(s), roi, None) for s in scores]
    out = detector._retry_crops(roi, corners, classified, pipe, top_k=1, box_px=box_px)
    return pipe, [p[0]["label"] for p, _ in out]


def test_crop_retry_is_capped_per_image_closest_to_the_floor_first(monkeypatch):
    monkeypatch.setattr(detector, "CROP_RETRY_MAX", 2)
    pipe, labels = _run_retry([0.10, 0.02, 0.90, 0.05, 0.12], box_px=[120.0] * 5)
    assert pipe.calls == [2]  # one batch, 2 crops
    assert labels == ["Better-9", "Card-1", "Card-1", "Card-1", "Better-9"]


def test_crop_retry_uses_the_small_box_floor():
    # 64 px boxes: floor 6, so conf 10 is not retried but conf 5 is; a 120 px box at 10 is.
    pipe, labels = _run_retry([0.10, 0.05, 0.10], box_px=[64.0, 64.0, 120.0])
    assert pipe.calls == [2]
    assert labels == ["Card-1", "Better-9", "Better-9"]


@pytest.mark.parametrize("retry_score, box_px, replaced", [
    (0.16, 64.0, True),     # small box: 16 >= CROP_RETRY_ACCEPT (15)
    (0.09, 64.0, False),    # small box: 9 < 15, though over its resolve floor (6)
    (0.15, 120.0, True),
    (0.12, 120.0, False),   # more confident but still unresolved: keep the original
    (0.14, 40.0, False),
    (0.30, 40.0, True),
])
def test_crop_retry_accept_floor(retry_score, box_px, replaced):
    _, labels = _run_retry([0.03], box_px=[box_px], pipe=_FixedPipeline(retry_score))
    assert labels == (["Better-9"] if replaced else ["Card-1"])


@pytest.mark.parametrize("rotation", [None, 0, 1, 2])
def test_crop_retry_turns_the_re_crop_like_the_chosen_rotation(monkeypatch, rotation):
    seen = []
    monkeypatch.setattr(detector, "retry_crop",
                        lambda bgr, corners, rot=None: (seen.append(rot), _solid_bgr(GREEN))[1])
    roi = _solid_bgr(RED)
    corners = [np.zeros((4, 2), np.float32)]
    detector._retry_crops(roi, corners, [(_preds(0.03), roi, rotation)], _FixedPipeline(), top_k=1, box_px=[120.0])
    assert seen == [rotation]


def test_crop_retry_never_retries_a_card_already_resolved(monkeypatch):
    # A retry trigger above the resolve floor must not swap out a resolved card.
    monkeypatch.setattr(detector, "CROP_RETRY_CONF", 30.0)
    monkeypatch.setattr(detector, "MIN_RESOLVE_CONF", 10.0)
    pipe, labels = _run_retry([0.12, 0.08], box_px=[120.0, 120.0], pipe=_FixedPipeline(0.5))
    assert pipe.calls == [1]
    assert labels == ["Card-1", "Better-9"]


def test_retry_crop_clamps_the_shrink():
    image = np.full((50, 50, 3), 200, np.uint8)
    corners = np.array([[40, 40], [40, 10], [10, 10], [10, 40]], dtype=np.float32)
    assert detector.retry_crop(image, corners, shrink=1.5).shape == (224, 224, 3)
    assert np.array_equal(detector.retry_crop(image, corners, shrink=1.5), detector.retry_crop(image, corners, shrink=0.4))


def test_download_youtube_reports_the_filter_refusal(monkeypatch, tmp_path):
    # yt-dlp does not raise when match_filter returns a string: it skips the video and download() returns.
    import sys
    import types

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, urls):
            assert self.opts["match_filter"]({"duration": 7200}) == "Video too long"

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    with pytest.raises(RuntimeError, match="Video too long"):
        video.download_youtube("https://youtu.be/x", str(tmp_path / "out.mp4"))
