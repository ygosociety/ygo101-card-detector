# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode test images to raw RGB for the Node harness (Node has no JPEG decoder).

usage: python -I dump_rgb.py <testset_dir> <out_dir>
Writes <name>.rgb (width*height*3 bytes) and index.json {name: [width, height]}.
"""
import json
import os
import sys

from PIL import Image

src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
index = {}
for f in sorted(os.listdir(src)):
    if not f.endswith(".jpg"):
        continue
    im = Image.open(os.path.join(src, f)).convert("RGB")
    open(os.path.join(out, f + ".rgb"), "wb").write(im.tobytes())
    index[f] = list(im.size)
json.dump(index, open(os.path.join(out, "index.json"), "w"))
print(len(index), "images")
