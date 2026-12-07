# SPDX-License-Identifier: AGPL-3.0-or-later
"""Client pipeline in Python: ONNX YOLO + ONNX ViT with onnxruntime, numpy/PIL only (no cv2,
no torch, no ultralytics), i.e. the same steps the browser worker does.

usage: python -I client_ref.py <yolo.onnx> <vit.onnx> <export_dir> <model_dir> <testset_dir> <out.json> [threads]
"""
import json
import os
import resource
import sys
import time

import numpy as np
import onnxruntime as ort
from PIL import Image

MIN_RESOLVE_CONF = 15.0
SMALL_BOX_PX, SMALL_BOX_MIN_PX, SMALL_BOX_CONF_SHARE, SMALL_BOX_BLUR = 90.0, 55.0, 0.4, 1.5
ROTATION_RETRY_CONF = 15.0
CONF, IOU, MAX_DET, IMGSZ = 0.25, 0.7, 300, 640
BATCH = 32


def letterbox(img: Image.Image):
    w, h = img.size
    r = min(IMGSZ / h, IMGSZ / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (IMGSZ - nw) / 2, (IMGSZ - nh) / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    canvas = np.full((IMGSZ, IMGSZ, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))
    x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return x, r, left, top


def cov(b):
    a, bb, c = b[:, 2] ** 2 / 12, b[:, 3] ** 2 / 12, b[:, 4]
    cs, sn = np.cos(c), np.sin(c)
    return a * cs ** 2 + bb * sn ** 2, a * sn ** 2 + bb * cs ** 2, (a - bb) * cs * sn


def probiou(b, eps=1e-7):
    x, y = b[:, 0], b[:, 1]
    a, bb, c = cov(b)
    x1, y1, a1, b1, c1 = x[:, None], y[:, None], a[:, None], bb[:, None], c[:, None]
    x2, y2, a2, b2, c2 = x[None], y[None], a[None], bb[None], c[None]
    den = (a1 + a2) * (b1 + b2) - (c1 + c2) ** 2 + eps
    t1 = ((a1 + a2) * (y1 - y2) ** 2 + (b1 + b2) * (x1 - x2) ** 2) / den * 0.25
    t2 = ((c1 + c2) * (x2 - x1) * (y1 - y2)) / den * 0.5
    t3 = np.log(((a1 + a2) * (b1 + b2) - (c1 + c2) ** 2)
                / (4 * np.sqrt(np.clip(a1 * b1 - c1 ** 2, 0, None) * np.clip(a2 * b2 - c2 ** 2, 0, None)) + eps) + eps) * 0.5
    bd = np.clip(t1 + t2 + t3, eps, 100.0)
    return 1 - np.sqrt(1.0 - np.exp(-bd) + eps)


def obb_boxes(out, r, left, top):
    p = out[0].T  # (8400, 6): cx cy w h score angle
    p = p[p[:, 4] > CONF]
    if not len(p):
        return np.zeros((0, 5), np.float32)
    p = p[np.argsort(-p[:, 4], kind="stable")]
    boxes = np.concatenate([p[:, :4], p[:, 5:6]], 1).astype(np.float64)
    iou = np.triu(probiou(boxes), 1)
    keep = np.nonzero((iou >= IOU).sum(0) <= 0)[0][:MAX_DET]
    b = boxes[keep]
    b[:, 0] -= left
    b[:, 1] -= top
    b[:, :4] /= r
    return b


def corners(b):
    cx, cy, w, h, a = b
    c, s = np.cos(a), np.sin(a)
    v1 = np.array([w / 2 * c, w / 2 * s])
    v2 = np.array([-h / 2 * s, h / 2 * c])
    ctr = np.array([cx, cy])
    return np.array([ctr + v1 + v2, ctr + v1 - v2, ctr - v1 - v2, ctr - v1 + v2])


def homography(src, dst):
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    a = np.array(a, np.float64)
    h = np.linalg.solve(a[:, :8], a[:, 8])
    return np.append(h, 1).reshape(3, 3)


def warp(rgb, pts):
    # cv2.getPerspectiveTransform(pts -> [[224,224],[224,0],[0,0],[0,224]]) + warpPerspective (bilinear,
    # border constant 0): sample each output pixel at Hinv * (x, y).
    out_pts = np.array([[224, 224], [224, 0], [0, 0], [0, 224]], np.float64)
    hinv = homography(out_pts, pts)
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float64)
    q = hinv @ np.stack([xx.ravel(), yy.ravel(), np.ones(224 * 224)])
    sx, sy = q[0] / q[2], q[1] / q[2]
    H, W = rgb.shape[:2]
    x0, y0 = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    fx, fy = (sx - x0)[:, None], (sy - y0)[:, None]
    img = rgb.astype(np.float32)

    def px(xi, yi):
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        v = np.zeros((len(xi), 3), np.float32)
        v[ok] = img[yi[ok], xi[ok]]
        return v
    v = (px(x0, y0) * (1 - fx) * (1 - fy) + px(x0 + 1, y0) * fx * (1 - fy)
         + px(x0, y0 + 1) * (1 - fx) * fy + px(x0 + 1, y0 + 1) * fx * fy)
    return np.clip(np.rint(v), 0, 255).astype(np.uint8).reshape(224, 224, 3)


def gauss_blur(img, sigma):
    k = int(round(sigma * 6 + 1)) | 1  # cv2's kernel size for 8-bit images
    x = np.arange(k) - k // 2
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    f = img.astype(np.float32)
    pad = k // 2
    p = np.pad(f, ((0, 0), (pad, pad), (0, 0)), mode="reflect")  # BORDER_REFLECT_101
    f = sum(g[i] * p[:, i:i + f.shape[1]] for i in range(k))
    p = np.pad(f, ((pad, pad), (0, 0), (0, 0)), mode="reflect")
    f = sum(g[i] * p[i:i + f.shape[0]] for i in range(k))
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def floor(min_conf, box_px):
    return min_conf * SMALL_BOX_CONF_SHARE if SMALL_BOX_MIN_PX <= box_px < SMALL_BOX_PX else min_conf


class Client:
    def __init__(self, yolo, vit, export_dir, model_dir, threads):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.yolo = ort.InferenceSession(yolo, so, providers=["CPUExecutionProvider"])
        self.vit = ort.InferenceSession(vit, so, providers=["CPUExecutionProvider"])
        self.labels = json.load(open(os.path.join(export_dir, "labels.json")))
        raw = json.load(open(os.path.join(model_dir, "id_map.json")))
        self.id_map = {int(k): v for k, v in raw.items()}
        self.card_ids = set(self.id_map.values())

    def card_id(self, image_id):
        if image_id is None:
            return None
        if image_id in self.id_map:
            return self.id_map[image_id]
        return image_id if image_id in self.card_ids else None

    def classify(self, crops):
        probs = []
        for i in range(0, len(crops), BATCH):
            x = np.stack(crops[i:i + BATCH]).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
            x = (x - 0.5) / 0.5
            logits = self.vit.run(None, {"pixel_values": x})[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            probs.append(e / e.sum(1, keepdims=True))
        return np.concatenate(probs) if probs else np.zeros((0, len(self.labels)))

    def detect(self, path):
        img = Image.open(path).convert("RGB")
        rgb = np.asarray(img)
        x, r, left, top = letterbox(img)
        boxes = obb_boxes(self.yolo.run(None, {"images": x})[0], r, left, top)
        heights = [float(max(b[2], b[3])) for b in boxes]
        crops = []
        for b, hpx in zip(boxes, heights):
            c = warp(rgb, corners(b))
            if hpx < SMALL_BOX_PX:
                c = gauss_blur(c, SMALL_BOX_BLUR)
            crops.append(c)
        p = self.classify(crops)
        best = [(float(p[i].max()), int(p[i].argmax())) for i in range(len(crops))]
        retry = [i for i in range(len(crops)) if best[i][0] * 100 < floor(ROTATION_RETRY_CONF, heights[i])]
        if retry:
            rot = [np.rot90(crops[i], k) for i in retry for k in (-1, 2, 1)]  # 90 cw, 180, 90 ccw
            pr = self.classify([np.ascontiguousarray(c) for c in rot])
            for j, i in enumerate(retry):
                for k in range(3):
                    s = float(pr[j * 3 + k].max())
                    if s > best[i][0]:
                        best[i] = (s, int(pr[j * 3 + k].argmax()))
        cards = []
        for (score, idx), hpx in zip(best, heights):
            label = self.labels[idx]
            parts = label.split("-")
            image_id = int(parts[-1]) if parts[-1].isdigit() else None
            import html
            name = html.unescape(" ".join(parts[:-1] if image_id is not None else parts))
            cid = self.card_id(image_id)
            conf = score * 100
            cards.append({"name": name, "card_id": cid, "image_id": image_id, "conf": conf, "box_px": hpx,
                          "resolved": cid is not None and cid > 0 and conf >= floor(MIN_RESOLVE_CONF, hpx)})
        return cards


if __name__ == "__main__":
    yolo, vit, export_dir, model_dir, test_dir, out_path = sys.argv[1:7]
    threads = int(sys.argv[7]) if len(sys.argv) > 7 else 4
    t = time.time()
    cl = Client(yolo, vit, export_dir, model_dir, threads)
    load_s = time.time() - t
    files = sorted(f for f in os.listdir(test_dir) if f.endswith(".jpg"))
    cl.detect(os.path.join(test_dir, files[0]))
    out = {"yolo": os.path.basename(yolo), "vit": os.path.basename(vit), "threads": threads, "load_s": load_s, "images": {}}
    for f in files:
        t = time.perf_counter()
        cards = cl.detect(os.path.join(test_dir, f))
        out["images"][f] = {"ms": (time.perf_counter() - t) * 1000, "cards": cards}
        print(f, len(cards), round(out["images"][f]["ms"]), flush=True)
    out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    json.dump(out, open(out_path, "w"), indent=1)
    print("max rss MB", out["max_rss_mb"])
