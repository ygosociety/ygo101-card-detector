# SPDX-License-Identifier: AGPL-3.0-or-later
"""T324 variant (C), hybrid: art hash (B) on every card, the 8-bit ViT (A) only on ambiguous cards.

run:   python -I hybrid.py run <yolo.onnx> <vit.onnx> <export_dir> <model_dir> <hash_prefix> <testset_dir> <out.json> [threads]
       Boxes = B's detector settings (conf 0.7, NMS 0.5). For EVERY box it stores the hash result (best
       distance, margin to the best DIFFERENT card) and the ViT result on the same box (A's crop, blur,
       rotation retry, resolve rule), so any routing rule can be evaluated offline.
sweep: python -I hybrid.py sweep <run.json> <server.json> <truth.json> <id_map.json>
       Rule: send a card to the ViT when dist > D or margin < M. Prints same-names (vs the server),
       card agreement, recall vs truth and the share of cards sent to the ViT, per (D, M).
"""
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def vit_cards(cl, rgb, boxes):
    """client_ref.Client.detect() steps after YOLO, on given boxes."""
    import html
    import client_ref as cr
    heights = [float(max(b[2], b[3])) for b in boxes]
    crops = []
    for b, hpx in zip(boxes, heights):
        c = cr.warp(rgb, cr.corners(b))
        crops.append(cr.gauss_blur(c, cr.SMALL_BOX_BLUR) if hpx < cr.SMALL_BOX_PX else c)
    p = cl.classify(crops)
    best = [(float(p[i].max()), int(p[i].argmax())) for i in range(len(crops))]
    retry = [i for i in range(len(crops)) if best[i][0] * 100 < cr.floor(cr.ROTATION_RETRY_CONF, heights[i])]
    if retry:
        pr = cl.classify([np.ascontiguousarray(np.rot90(crops[i], k)) for i in retry for k in (-1, 2, 1)])
        for j, i in enumerate(retry):
            for k in range(3):
                s = float(pr[j * 3 + k].max())
                if s > best[i][0]:
                    best[i] = (s, int(pr[j * 3 + k].argmax()))
    out = []
    for (score, idx), hpx in zip(best, heights):
        parts = cl.labels[idx].split("-")
        image_id = int(parts[-1]) if parts[-1].isdigit() else None
        name = html.unescape(" ".join(parts[:-1] if image_id is not None else parts))
        cid = cl.card_id(image_id)
        conf = score * 100
        out.append({"name": name, "card_id": cid, "image_id": image_id, "conf": conf,
                    "resolved": cid is not None and cid > 0 and conf >= cr.floor(cr.MIN_RESOLVE_CONF, hpx)})
    return out


def run(yolo, vit, export_dir, model_dir, prefix, test_dir, out_path, threads=4):
    import client_ref as cr
    from arthash import HashClient
    hc = HashClient(yolo, prefix, threads, 80)
    cl = cr.Client(yolo, vit, export_dir, model_dir, threads)
    res = {}
    for f in sorted(x for x in os.listdir(test_dir) if x.endswith(".jpg")):
        t = time.perf_counter()
        cards, boxes, img = hc.detect(os.path.join(test_dir, f), want_boxes=True)
        th = time.perf_counter() - t
        t = time.perf_counter()
        v = vit_cards(cl, np.asarray(img), boxes)
        tv = time.perf_counter() - t
        for c, w in zip(cards, v):
            c["vit"] = w
        res[f] = {"hash_ms": th * 1000, "vit_all_ms": tv * 1000, "cards": cards}
        print(f, len(cards), round(th * 1000), round(tv * 1000), flush=True)
    json.dump({"images": res}, open(out_path, "w"), indent=1)


def route(c, D, M):
    return c["dist"] > D or c["margin"] < M


def evaluate(run_j, server, truth, idm, D, M):
    def tids(t):
        return Counter(t["card_ids"]) if isinstance(t, dict) else Counter(idm.get(i, i) for i in t)
    n = match = same_ids = inter = maxn = hit = tot = sent = cards = 0
    per = {}
    for f, im in run_j["images"].items():
        out = []
        for c in im["cards"]:
            cards += 1
            if route(c, D, M):
                sent += 1
                out.append(c["vit"])
            else:
                out.append({**c, "resolved": True})
        cn = Counter(x["name"] for x in out if x["resolved"])
        ci = Counter(x["card_id"] for x in out if x["resolved"])
        sn = Counter(x["name"] for x in server["images"][f]["cards"] if x["resolved"])
        t = tids(truth[f])
        n += 1
        match += cn == sn
        same_ids += ci == Counter(x["card_id"] for x in server["images"][f]["cards"] if x["resolved"])
        k = f.split("_")[0]
        per.setdefault(k, [0, 0])
        per[k][0] += cn == sn
        per[k][1] += 1
        inter += sum((cn & sn).values())
        maxn += max(sum(cn.values()), sum(sn.values()))
        hit += sum((ci & t).values())
        tot += sum(t.values())
    return {"D": D, "M": M, "same": match, "n": n, "same_pct": 100 * match / n, "ids": same_ids, "agree_pct": 100 * inter / maxn,
            "recall_pct": 100 * hit / tot, "sent_pct": 100 * sent / cards, "per": per}


def sweep(run_path, server_path, truth_path, idm_path):
    r, s, t = (json.load(open(p)) for p in (run_path, server_path, truth_path))
    idm = {int(k): v for k, v in json.load(open(idm_path)).items()}
    rows = [evaluate(r, s, t, idm, D, M) for D in (256, 88, 80, 72, 64, 56) for M in (0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 300)]
    rows.sort(key=lambda x: (x["sent_pct"], -x["same_pct"]))
    print(" D   M  sent%  same-names  same-ids  agree%  recall%   per kind")
    front = -1
    for x in rows:
        tag = "*" if x["same_pct"] > front else " "
        front = max(front, x["same_pct"])
        print(f"{tag}{x['D']:3d} {x['M']:3d} {x['sent_pct']:5.1f}  {x['same']:2d}/{x['n']} {x['same_pct']:5.1f}%  {x['ids']:2d}/{x['n']}  {x['agree_pct']:5.1f}  {x['recall_pct']:5.1f}   "
              + " ".join(f"{k} {a}/{b}" for k, (a, b) in sorted(x["per"].items())))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:9], *(int(a) for a in sys.argv[9:10]))
    else:
        sweep(*sys.argv[2:6])
