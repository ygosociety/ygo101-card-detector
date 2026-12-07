# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the T324 gate test set: no personal data, nothing downloaded.

usage: python -I gen_testset.py <cards_dir> <labels.json> <bench_dir> <out_dir>

- bench/<deck>.jpg: the 4 ygo101 "Export as Image" renders of public tournament decks in
  ygo101-card-detector/bench/images, at scale 1 and at 0.5 + JPEG q70 (the bench's phone case).
- single_XXX.jpg: one card render from ygo-data/data/images/cards on a noisy background,
  perspective-jittered, rotated (0/90/180/270 plus up to +-8 degrees), blurred, brightness
  shifted, a soft glare spot, JPEG q40-75. Like a phone photo of a card.
- grid_XXX.jpg: 8-40 card renders in rows on a dark background (90-170 px tall cards),
  JPEG q70-90. Like a screenshot of a deck list.
Cards are drawn at random (seed 324) from the classifier labels whose image file exists.
truth.json: file -> list of image ids shown.
"""
import json
import math
import os
import random
import shutil
import sys

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

cards_dir, labels_path, bench_dir, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
rng = random.Random(324)
labels = json.load(open(labels_path))
ids = []
for lab in labels:
    s = lab.rsplit("-", 1)[-1]
    if s.isdigit() and os.path.exists(os.path.join(cards_dir, f"{s}.jpg")):
        ids.append(int(s))
ids = sorted(set(ids))
print("labels with a local image:", len(ids), "of", len(labels))
truth = {}


def card(img_id):
    return Image.open(os.path.join(cards_dir, f"{img_id}.jpg")).convert("RGB")


def background(w, h):
    base = np.array([rng.randint(30, 220) for _ in range(3)], dtype=np.float32)
    gy = np.linspace(-40, 40, h, dtype=np.float32)[:, None, None]
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    noise = nrng.normal(0, 12, (h, w, 3)).astype(np.float32)
    return Image.fromarray(np.clip(base + gy + noise, 0, 255).astype(np.uint8))


def find_coeffs(dst, src):
    # PIL perspective coefficients mapping output (dst) points to input (src) points.
    a = []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    b = np.array(src, dtype=np.float64).reshape(8)
    return np.linalg.solve(np.array(a, dtype=np.float64), b).tolist()


for i in range(60):
    cid = rng.choice(ids)
    W, H = 720, 960
    bg = background(W, H)
    c = card(cid)
    ch = rng.randint(320, 620)
    cw = round(ch * c.width / c.height)
    c = c.resize((cw, ch), Image.BILINEAR)
    rot = rng.choice([0, 0, 90, 180, 270])
    if rot:
        c = c.rotate(rot, expand=True)
    cw, ch = c.size
    # quad in the output: card centred, corners jittered, then small tilt
    cx, cy = W / 2 + rng.uniform(-60, 60), H / 2 + rng.uniform(-60, 60)
    tilt = math.radians(rng.uniform(-8, 8))
    j = 0.07
    quad = []
    for (sx, sy) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        x = sx * cw / 2 * (1 + rng.uniform(-j, j))
        y = sy * ch / 2 * (1 + rng.uniform(-j, j))
        quad.append((cx + x * math.cos(tilt) - y * math.sin(tilt), cy + x * math.sin(tilt) + y * math.cos(tilt)))
    src = [(0, 0), (cw, 0), (cw, ch), (0, ch)]
    coeffs = find_coeffs(quad, src)
    warped = c.transform((W, H), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
    mask = Image.new("L", c.size, 255).transform((W, H), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
    bg.paste(warped, (0, 0), mask)
    img = bg
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.2))
    if rng.random() < 0.5:
        a = np.array(img).astype(np.float32)
        gx, gy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        yy, xx = np.mgrid[0:H, 0:W]
        g = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (rng.uniform(40, 110) ** 2))))
        a += g[..., None] * rng.uniform(40, 110)
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    blur = rng.uniform(0, 1.3)
    if blur > 0.2:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    name = f"single_{i:03d}.jpg"
    img.save(os.path.join(out, name), quality=rng.randint(40, 75))
    truth[name] = [cid]

for i in range(20):
    n = rng.randint(8, 40)
    chh = rng.randint(90, 170)
    cww = round(chh * 813 / 1185)
    per_row = rng.randint(5, 10)
    rows = math.ceil(n / per_row)
    gap = rng.randint(2, 10)
    W = per_row * (cww + gap) + 40
    H = rows * (chh + gap) + 80
    bg = Image.new("RGB", (W, H), tuple(rng.randint(10, 50) for _ in range(3)))
    shown = []
    for k in range(n):
        cid = rng.choice(ids)
        r, col = divmod(k, per_row)
        bg.paste(card(cid).resize((cww, chh), Image.LANCZOS), (20 + col * (cww + gap), 60 + r * (chh + gap)))
        shown.append(cid)
    name = f"grid_{i:03d}.jpg"
    bg.save(os.path.join(out, name), quality=rng.randint(70, 90))
    truth[name] = shown

decks = json.load(open(os.path.join(bench_dir, "decks.json")))
for d in decks:
    src = Image.open(os.path.join(bench_dir, "images", d["file"])).convert("RGB")
    stem = os.path.splitext(d["file"])[0]
    shutil.copyfile(os.path.join(bench_dir, "images", d["file"]), os.path.join(out, f"bench_{stem}_1.jpg"))
    half = src.resize((round(src.width * 0.5), round(src.height * 0.5)), Image.BOX)
    half.save(os.path.join(out, f"bench_{stem}_0.5.jpg"), quality=70)
    truth[f"bench_{stem}_1.jpg"] = {"card_ids": [c["id"] for c in d["cards"]]}
    truth[f"bench_{stem}_0.5.jpg"] = {"card_ids": [c["id"] for c in d["cards"]]}

json.dump(truth, open(os.path.join(out, "truth.json"), "w"), indent=0)
print("images:", len(truth))
