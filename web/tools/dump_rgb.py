# SPDX-License-Identifier: AGPL-3.0-or-later
"""Decode test images to raw RGB for the Node harness (Node has no JPEG decoder).

usage: python -I dump_rgb.py <testset_dir> <out_dir> [--letterbox name.jpg ...]
Writes <name>.rgb (width*height*3 bytes) and index.json {name: [width, height]}.
With --letterbox: only writes <name>.lb.rgb, the PIL BILINEAR copy at letterbox size (what the
browser worker gets from its canvas resize), for the named files.
"""
import json
import os
import sys

from PIL import Image

src, out = sys.argv[1:3]
if len(sys.argv) > 3 and sys.argv[3] == "--letterbox":
    for f in sys.argv[4:]:
        im = Image.open(os.path.join(src, f)).convert("RGB")
        w, h = im.size
        r = min(640 / h, 640 / w)
        open(os.path.join(out, f + ".lb.rgb"), "wb").write(im.resize((round(w * r), round(h * r)), Image.BILINEAR).tobytes())
        print(f, round(w * r), round(h * r))
    sys.exit()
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
