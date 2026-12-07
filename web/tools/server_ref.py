# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference: the server's PyTorch path (ygo101-card-detector detector.detect) on local files.

usage: python server_ref.py <detector_repo> <model_dir> <testset_dir> <out.json> [device]
Same code as prod (detector.py at d58d9b9), with the model files taken from model_dir
instead of the HF cache. Offline: no hub calls, ultralytics online checks off.
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YGO_USE_INDEX"] = "false"

repo, model_dir, test_dir, out_path = sys.argv[1:5]
device = sys.argv[5] if len(sys.argv) > 5 else "cpu"
# Model files come from a local HF cache dir (HF_HUB_CACHE) of symlinks to model_dir.
os.environ["YGO_ID_MAP"] = os.path.join(model_dir, "id_map.json")
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.dirname(out_path), "ultra-cfg"))
sys.path.insert(0, repo)

import json
import resource
import time

import detector

detector.pick_device = lambda: device

t = time.time()
detector.load()
load_s = time.time() - t
files = sorted(f for f in os.listdir(test_dir) if f.endswith(".jpg"))
detector.detect(os.path.join(test_dir, files[0]))  # warm-up
out = {"device": device, "load_s": load_s, "images": {}}
for f in files:
    t = time.perf_counter()
    r = detector.detect(os.path.join(test_dir, f))
    ms = (time.perf_counter() - t) * 1000
    out["images"][f] = {
        "ms": ms,
        "cards": [{
            "name": c["name"], "card_id": c["card_id"], "image_id": c["image_id"], "conf": c["conf"],
            "box_px": c["box_px"],
            "resolved": detector.is_resolved(c["card_id"], c["conf"], box_px=c["box_px"]),
        } for c in r["cards"]],
    }
    print(f, len(r["cards"]), round(ms), flush=True)
out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
json.dump(out, open(out_path, "w"), indent=1)
print("max rss MB", out["max_rss_mb"])
