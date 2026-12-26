# SPDX-License-Identifier: AGPL-3.0-or-later
"""T324 variant (B): YOLO boxes + perceptual hash of the card's ART region (no ViT).

Own implementation of the idea (GetDeck has no licence: no code taken from it).
- Art region = fixed fractions of the card box, one layout for normal frames, one for pendulum.
- Hash = 256 bits: art crop 128x128 -> grey -> 32x32 box mean -> 2-D DCT-II -> the 16x16 lowest
  frequencies -> bit = coefficient > median of those 256 (DC excluded from the median).
- Match = Hamming distance against the index of the same frame type (the query is hashed with both
  layouts, each against its own subset), at 5 shifts (0, +-1 px x, +-1 px y at 128 px scale) and the
  2 upright orientations the box allows (long side vertical, 0 and 180 deg); best distance wins.
- Detector = our YOLO11s-OBB (1 class), conf 0.7, NMS (probiou) 0.5. Its ONNX graph is fixed at 640.

usage:
  python -I arthash.py index <cards_dir> <cards.json> <labels.json> <out_prefix>
  python -I arthash.py names <out_prefix> <labels.json> <id_map.json> [run.json ...]   (server ids + names)
  python -I arthash.py run <yolo.onnx> <out_prefix(index)> <testset_dir> <out.json> [threads] [max_dist]
"""
import hashlib
import html
import json
import os
import resource
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

A = 128  # art crop side
# (x0, y0, x1, y1) as fractions of the card (width, height)
ART = {
    0: (16 / 130, 34 / 186, 114 / 130, 131 / 186),   # normal frame
    1: (26 / 405, 106 / 591, 379 / 405, 367 / 591),  # pendulum frame
}
SHIFTS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
CONF, IOU = 0.7, 0.5
MAX_DIST = 80  # random pairs sit at ~128 +- 8


def _dct_matrix(n):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


D32 = _dct_matrix(32)[:16]  # 16 lowest frequencies of a 32-point DCT-II
PACK = 1 << np.arange(64, dtype=np.uint64)


def phash(rgb128):
    """rgb128: (..., 128, 128, 3) uint8/float -> (..., 4) uint64 (256 bits)."""
    g = rgb128[..., 0] * 0.299 + rgb128[..., 1] * 0.587 + rgb128[..., 2] * 0.114
    g = g.reshape(*g.shape[:-2], 32, 4, 32, 4).mean((-1, -3))
    c = D32 @ g @ D32.T  # (..., 16, 16)
    flat = c.reshape(*c.shape[:-2], 256)
    med = np.median(flat[..., 1:], -1, keepdims=True)
    bits = (flat > med).reshape(*flat.shape[:-1], 4, 64).astype(np.uint64)
    return (bits * PACK).sum(-1, dtype=np.uint64)


def hamming(q, idx):
    """q (m, 4) uint64, idx (n, 4) uint64 -> (m, n) distances."""
    return np.bitwise_count(q[:, None, :] ^ idx[None]).sum(-1)


# ---------------------------------------------------------------- index
def build_index(cards_dir, cards_json, labels_json, prefix):
    cards = json.load(open(cards_json))["data"]
    labels = json.load(open(labels_json))
    label_name = {}
    for lab in labels:
        parts = lab.split("-")
        if parts[-1].isdigit():
            label_name[int(parts[-1])] = html.unescape(" ".join(parts[:-1]))
    img_card = {}
    for c in cards:
        ft = str(c.get("frameType", ""))
        imgs = c.get("card_images")
        if isinstance(imgs, str):
            import ast
            imgs = ast.literal_eval(imgs)
        for im in imgs or [{"id": c["id"]}]:
            img_card[int(im["id"])] = (int(c["id"]), "pendulum" in ft, c["name"])
    files = sorted(f for f in os.listdir(cards_dir) if f.endswith(".jpg") and f[:-4].isdigit())
    ids, cids, pend, names, hashes = [], [], [], [], []
    t = time.time()
    for n, f in enumerate(files):
        iid = int(f[:-4])
        if iid not in img_card:
            continue
        cid, p, name = img_card[iid]
        im = Image.open(os.path.join(cards_dir, f)).convert("RGB")
        W, H = im.size
        x0, y0, x1, y1 = ART[int(p)]
        art = im.crop((round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H))).resize((A, A), Image.BOX)
        hashes.append(phash(np.asarray(art, np.float32)))
        ids.append(iid)
        cids.append(cid)
        pend.append(int(p))
        names.append(label_name.get(iid, name.replace("-", " ")))
        if n % 2000 == 0:
            print(n, len(files), round(time.time() - t), flush=True)
    h = np.stack(hashes).astype("<u8")
    h.tofile(prefix + ".bin")
    json.dump({"bits": 256, "bin_sha256": hashlib.sha256(h.tobytes()).hexdigest(), "image_ids": ids, "card_ids": cids, "pendulum": pend, "names": names},
              open(prefix + ".json", "w"))
    print("index", len(ids), "pendulum", sum(pend), "bin bytes", h.nbytes, "s", round(time.time() - t))


def fix_names(prefix, labels_json, id_map_json, out_runs=()):
    """Give each index entry the SERVER's card id (id_map) and the server's name for that card (the ViT
    label of any image of the same card), so a renamed card is not counted as a different name. Then
    rewrite name/card_id of the hash results in the given run JSONs (by image_id)."""
    meta = json.load(open(prefix + ".json"))
    idm = {int(k): v for k, v in json.load(open(id_map_json)).items()}
    by_card = {}
    by_img = {}
    for lab in json.load(open(labels_json)):
        parts = lab.split("-")
        if parts[-1].isdigit():
            iid = int(parts[-1])
            nm = html.unescape(" ".join(parts[:-1]))
            by_img[iid] = nm
            by_card.setdefault(idm.get(iid, iid), nm)
    changed = 0
    for i, iid in enumerate(meta["image_ids"]):
        cid = idm.get(iid, meta["card_ids"][i])
        nm = by_img.get(iid) or by_card.get(cid) or meta["names"][i]
        changed += (cid, nm) != (meta["card_ids"][i], meta["names"][i])
        meta["card_ids"][i], meta["names"][i] = cid, nm
    json.dump(meta, open(prefix + ".json", "w"))
    print("index entries changed", changed)
    look = {iid: (meta["names"][i], meta["card_ids"][i]) for i, iid in enumerate(meta["image_ids"])}
    for p in out_runs:
        r = json.load(open(p))
        for im in r["images"].values():
            for c in im["cards"]:
                c["name"], c["card_id"] = look[c["image_id"]]
        json.dump(r, open(p, "w"), indent=1)
        print("relabelled", p)


def load_index(prefix):
    meta = json.load(open(prefix + ".json"))
    h = np.fromfile(prefix + ".bin", "<u8").reshape(-1, 4)
    p = np.array(meta["pendulum"], bool)
    return meta, h, p


# ---------------------------------------------------------------- query
def art_patches(rgb, pts, frame):
    """pts: the box corners in client_ref.corners() order. Returns (n, 128, 128, 3) float32 patches:
    2 upright orientations x 5 shifts, art region of layout `frame`."""
    from client_ref import homography
    # corners() order maps to out (224,224),(224,0),(0,0),(0,224): BR, TR, TL, BL of the w x h frame.
    br, tr, tl, bl = pts
    sides = [np.linalg.norm(tr - tl), np.linalg.norm(bl - tl)]  # top edge (w), left edge (h)
    quads = [(tl, tr, br, bl), (br, bl, tl, tr)] if sides[1] >= sides[0] else [(bl, tl, tr, br), (tr, br, bl, tl)]
    x0, y0, x1, y1 = ART[frame]
    span = max(sides) * max(x1 - x0, y1 - y0)
    s = max(1, int(np.ceil(span / A)))  # supersample when the source art is bigger than 128 px
    n = (A + 2) * s
    out = []
    H, W = rgb.shape[:2]
    for q in quads:
        # unit card square (u, v) in [0,1]^2 -> source, via the card's corners TL, TR, BR, BL
        hm = homography(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64), np.array(q, np.float64))
        g = (np.arange(n) + 0.5) / s - 1  # patch pixel centre in 128-px art units, 1 px margin
        u = x0 + g / A * (x1 - x0)
        v = y0 + g / A * (y1 - y0)
        uu, vv = np.meshgrid(u, v)
        z = hm[2, 0] * uu + hm[2, 1] * vv + hm[2, 2]
        sx = (hm[0, 0] * uu + hm[0, 1] * vv + hm[0, 2]) / z - 0.5
        sy = (hm[1, 0] * uu + hm[1, 1] * vv + hm[1, 2]) / z - 0.5
        sx = np.clip(sx, 0, W - 1.001)
        sy = np.clip(sy, 0, H - 1.001)
        xi, yi = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
        fx, fy = (sx - xi)[..., None], (sy - yi)[..., None]
        img = rgb
        p = (img[yi, xi] * (1 - fx) * (1 - fy) + img[yi, xi + 1] * fx * (1 - fy)
             + img[yi + 1, xi] * (1 - fx) * fy + img[yi + 1, xi + 1] * fx * fy)
        if s > 1:
            p = p.reshape(A + 2, s, A + 2, s, 3).mean((1, 3))
        for dx, dy in SHIFTS:
            out.append(p[1 + dy:1 + dy + A, 1 + dx:1 + dx + A])
    return np.stack(out).astype(np.float32)


class HashClient:
    def __init__(self, yolo, prefix, threads, max_dist):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.yolo = ort.InferenceSession(yolo, so, providers=["CPUExecutionProvider"])
        self.meta, self.h, self.p = load_index(prefix)
        self.sub = {f: np.nonzero(self.p == bool(f))[0] for f in (0, 1)}
        self.cids = np.array(self.meta["card_ids"])
        self.max_dist = max_dist

    def detect(self, path, timing=None, want_boxes=False):
        import client_ref as cr
        cr.CONF, cr.IOU = CONF, IOU
        t0 = time.perf_counter()
        img = Image.open(path).convert("RGB")
        rgb = np.asarray(img).astype(np.float32)
        x, r, left, top = cr.letterbox(img)
        boxes = cr.obb_boxes(self.yolo.run(None, {"images": x})[0], r, left, top)
        t1 = time.perf_counter()
        cards = self.match(rgb, boxes)
        if timing is not None:
            timing.append(((t1 - t0) * 1000, (time.perf_counter() - t1) * 1000))
        if want_boxes:
            return cards, boxes, img
        return cards

    def match(self, rgb, boxes):
        import client_ref as cr
        m = self.meta
        cids = self.cids
        cards = []
        for b in boxes:
            pts = cr.corners(b)
            d = np.full(len(cids), 1 << 30)
            for f in (0, 1):
                hq = phash(art_patches(rgb, pts, f))
                d[self.sub[f]] = hamming(hq, self.h[self.sub[f]]).min(0)
            k = int(d.argmin())
            dist = int(d[k])
            second = int(d[cids != cids[k]].min())  # best distance of a DIFFERENT card (alt arts don't count)
            cards.append({"name": m["names"][k], "card_id": m["card_ids"][k], "image_id": m["image_ids"][k],
                          "dist": dist, "second": second, "margin": second - dist,
                          "conf": 100 * (1 - dist / 256), "box_px": float(max(b[2], b[3])),
                          "resolved": dist <= self.max_dist})
        return cards


if __name__ == "__main__":
    if sys.argv[1] == "index":
        build_index(*sys.argv[2:6])
        sys.exit()
    if sys.argv[1] == "names":  # names <prefix> <labels.json> <id_map.json> [run.json ...]
        fix_names(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
        sys.exit()
    yolo, prefix, test_dir, out_path = sys.argv[2:6]
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    max_dist = int(sys.argv[7]) if len(sys.argv) > 7 else MAX_DIST
    t = time.time()
    cl = HashClient(yolo, prefix, threads, max_dist)
    load_s = time.time() - t
    files = sorted(f for f in os.listdir(test_dir) if f.endswith(".jpg"))
    cl.detect(os.path.join(test_dir, files[0]))
    out = {"yolo": os.path.basename(yolo) + " conf0.7 nms0.5", "vit": "arthash256", "threads": threads,
           "max_dist": max_dist, "load_s": load_s, "images": {}}
    for f in files:
        tm = []
        t = time.perf_counter()
        cards = cl.detect(os.path.join(test_dir, f), tm)
        out["images"][f] = {"ms": (time.perf_counter() - t) * 1000, "yolo_ms": tm[0][0], "hash_ms": tm[0][1], "cards": cards}
        print(f, len(cards), round(out["images"][f]["ms"]), flush=True)
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    json.dump(out, open(out_path, "w"), indent=1)
    print("max rss MB", out["max_rss_mb"])
