# SPDX-License-Identifier: AGPL-3.0-or-later
"""Assemble a LOCAL on-device detector folder (symlinks, no copies) + manifest.json, for dev runs.

usage: python -I make_model_dir.py <out_dir> <version> <worker.js> <ort_dist_dir> yolo=<f> vit=<f> labels=<f> idMap=<f> hashBin=<f> hashMeta=<f>
"""
import hashlib
import json
import os
import sys

out, version, worker, ort_dir, *pairs = sys.argv[1:]
os.makedirs(out, exist_ok=True)


def link(src, name):
    dst = os.path.join(out, name)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


link(worker, "card-detector-hybrid.worker.js")
for f in os.listdir(ort_dir):
    if f.startswith(("ort.", "ort-")) and not f.endswith(".map"):
        link(os.path.join(ort_dir, f), f)
files = {}
for kv in pairs:
    key, src = kv.split("=", 1)
    name = os.path.basename(src)
    link(src, name)
    h = hashlib.sha256()
    with open(src, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    files[key] = {"path": name, "bytes": os.path.getsize(src), "sha256": h.hexdigest()}
json.dump({"version": version, "source": "https://github.com/ygosociety/ygo101-card-detector", "license": "AGPL-3.0-or-later",
           "files": files}, open(os.path.join(out, "manifest.json"), "w"), indent=1)
print(json.dumps(files, indent=1))
