#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Build a nearest-neighbor feature index from ygo101 card images.

Downloads card images from cdn.ygo101.com, extracts ViT embeddings,
and saves an index that app.py uses instead of the HichTala classifier.

Usage:
  python build_index.py                # build index (downloads images on demand)
  python build_index.py --workers 16   # more parallel downloads
  python build_index.py --batch 64     # larger embedding batch (needs more RAM/VRAM)
"""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

import card_ids
from builder_common import Card, download_one, fetch_cards, slug
from detector import VIT_ID, pick_device

INDEX_DIR = Path("index")

log = logging.getLogger("ygo-builder")

# (image path, label, card name)
Entry = tuple[Path, str, str]


def download_images(cards: list[Card], images_dir: Path, workers: int) -> tuple[int, int]:
    tasks: list[tuple[int, Path]] = []
    for card in cards:
        for img in card.get("card_images", []):
            dest = images_dir / f"{img['id']}.jpg"
            tasks.append((img["id"], dest))

    already = sum(1 for _, d in tasks if d.exists() and d.stat().st_size > 0)
    print(f"Downloading images... ({already}/{len(tasks)} already cached)")

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_one, iid, dest): dest for iid, dest in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            if future.result():
                ok += 1
            else:
                fail += 1
            if i % 1000 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}  ok={ok}  fail={fail}")

    return ok, fail


def load_batch(batch: list[Entry]) -> tuple[list[Image.Image], list[str], list[str]]:
    """Open the images of one batch. An unreadable image is logged and dropped
    together with its label and name, so it never gets an embedding."""
    images: list[Image.Image] = []
    labels: list[str] = []
    names: list[str] = []
    for path, label, name in batch:
        try:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        except Exception as e:
            log.warning("skip unreadable image %s (%s): %s", path, label, e)
            continue
        labels.append(label)
        names.append(name)
    return images, labels, names


def extract_embeddings(
    cards: list[Card], images_dir: Path, batch_size: int, device: str
) -> tuple[np.ndarray, list[str], list[str]]:
    print(f"Extracting embeddings on {device}...")

    processor = AutoImageProcessor.from_pretrained(VIT_ID, use_fast=True)
    model = AutoModel.from_pretrained(VIT_ID).to(device)
    model.train(False)  # set to inference mode

    entries: list[Entry] = []
    for card in cards:
        name_slug = slug(card["name"])
        for img in card.get("card_images", []):
            path = images_dir / f"{img['id']}.jpg"
            if path.exists() and path.stat().st_size > 0:
                label = f"{name_slug}-{img['id']}"
                entries.append((path, label, card["name"]))

    print(f"  {len(entries)} images to embed")

    all_embeddings: list[np.ndarray] = []
    all_labels: list[str] = []
    all_names: list[str] = []

    for i in range(0, len(entries), batch_size):
        images, labels, names = load_batch(entries[i:i + batch_size])

        if images:
            inputs = processor(images=images, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                embeds = outputs.last_hidden_state[:, 0, :].cpu().float().numpy()

            all_embeddings.append(embeds)
            all_labels.extend(labels)
            all_names.extend(names)

        if (i // batch_size) % 20 == 0 or i + batch_size >= len(entries):
            print(f"  {min(i + batch_size, len(entries))}/{len(entries)}")

    embeddings = np.vstack(all_embeddings).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= np.maximum(norms, 1e-8)

    return embeddings, all_labels, all_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ygo101 nearest-neighbor card index")
    parser.add_argument("--images", default="index/images", help="Image cache directory")
    parser.add_argument("--workers", type=int, default=12, help="Download workers")
    parser.add_argument("--batch", type=int, default=32, help="Embedding batch size")
    args = parser.parse_args()

    images_dir = Path(args.images)
    images_dir.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    device = pick_device()

    cards = fetch_cards()
    download_images(cards, images_dir, workers=args.workers)
    embeddings, labels, names = extract_embeddings(cards, images_dir, args.batch, device)

    np.save(INDEX_DIR / "embeddings.npy", embeddings)
    with open(INDEX_DIR / "labels.json", "w") as f:
        json.dump({"labels": labels, "names": names}, f)
    # Labels end in an image id; the detector maps it back to the catalogue card id.
    id_map = card_ids.build(cards)
    card_ids.save(id_map, INDEX_DIR / "id_map.json")

    print(f"\nIndex saved -> {INDEX_DIR}/")
    print(f"  embeddings.npy  shape={embeddings.shape}")
    print(f"  labels.json     {len(labels)} entries")
    print(f"  id_map.json     {len(id_map)} image ids")


if __name__ == "__main__":
    main()
