# SPDX-License-Identifier: AGPL-3.0-or-later
"""T324 gate: client ONNX vs server PyTorch on the same images.

usage: python -I gate.py <server.json> <client.json> <truth.json> <id_map.json>
- image match: the multiset of RESOLVED card names is the same (target >= 95 % of images);
  same-ids: the same with card ids (a renamed card has 2 labels, so names can differ for one card)
- card agreement: sum over images of |multiset intersection| / sum of max(|server|, |client|)
- recall vs truth: resolved cards that match a truth card (multiset, by card id) / truth cards
"""
import json
import statistics as st
import sys
from collections import Counter

s, c, truth, idm = (json.load(open(p)) for p in sys.argv[1:5])
idm = {int(k): v for k, v in idm.items()}


def names(img):
    return Counter(x["name"] for x in img["cards"] if x["resolved"])


def ids(img):
    return Counter(x["card_id"] for x in img["cards"] if x["resolved"])


def truth_ids(t):
    if isinstance(t, dict):
        return Counter(t["card_ids"])
    return Counter(idm.get(i, i) for i in t)


rows = {}
for f, simg in s["images"].items():
    cimg = c["images"][f]
    kind = f.split("_")[0]
    sn, cn = names(simg), names(cimg)
    t = truth_ids(truth[f])
    r = rows.setdefault(kind, {"n": 0, "match": 0, "ids": 0, "inter": 0, "maxn": 0, "truth": 0, "s_hit": 0, "c_hit": 0,
                               "s_ms": [], "c_ms": [], "diff": []})
    r["n"] += 1
    r["match"] += sn == cn
    r["ids"] += ids(simg) == ids(cimg)
    r["inter"] += sum((sn & cn).values())
    r["maxn"] += max(sum(sn.values()), sum(cn.values()))
    r["truth"] += sum(t.values())
    r["s_hit"] += sum((ids(simg) & t).values())
    r["c_hit"] += sum((ids(cimg) & t).values())
    r["s_ms"].append(simg["ms"])
    r["c_ms"].append(cimg["ms"])
    if sn != cn:
        r["diff"].append((f, dict(sn - cn), dict(cn - sn)))

tot = {k: sum(r[k] for r in rows.values()) for k in ("n", "match", "ids", "inter", "maxn", "truth", "s_hit", "c_hit")}
print(f"client {c.get('vit')} + {c.get('yolo')} vs server ({s.get('device')})")
for kind, r in sorted(rows.items()) + [("ALL", {**tot, "s_ms": sum((r["s_ms"] for r in rows.values()), []),
                                                 "c_ms": sum((r["c_ms"] for r in rows.values()), []), "diff": []})]:
    print(f"{kind:7s} imgs {r['n']:3d}  same-names {r['match']}/{r['n']} = {100*r['match']/r['n']:.1f}%  same-ids {r['ids']}/{r['n']}  "
          f"card-agree {100*r['inter']/max(r['maxn'],1):.1f}%  recall server {100*r['s_hit']/r['truth']:.1f}% "
          f"client {100*r['c_hit']/r['truth']:.1f}%  ms median server {st.median(r['s_ms']):.0f} client {st.median(r['c_ms']):.0f}")
print("peak RSS MB server", round(s.get("max_rss_mb", 0)), "client", round(c.get("max_rss_mb", 0)))
for r in rows.values():
    for d in r["diff"]:
        print("  diff", d[0], "server-only", d[1], "client-only", d[2])
