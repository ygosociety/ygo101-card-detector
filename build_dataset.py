#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Build a YGO card image dataset from the ygo101 API and CDN.
Produces a HuggingFace-compatible dataset usable with draw2.

Label format: "{Card-Name-With-Dashes}-{image_id}"
  e.g. "Dark-Magician-46986420"
  draw2 recovers the name with: " ".join(label.split("-")[:-1])

Usage:
  python build_dataset.py                    # download images + save metadata
  python build_dataset.py --hf               # also build HuggingFace dataset on disk
  python build_dataset.py --hf --push HUB_ID # push to HuggingFace Hub
  python build_dataset.py --workers 16       # more parallel downloads
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

from builder_common import Card, download_one, fetch_cards, slug

if TYPE_CHECKING:
    from datasets import Dataset

# (image_id, dest_path, label)
Task = tuple[int, Path, str]


def build_tasks(cards: list[Card], images_dir: Path) -> list[Task]:
    """Return (image_id, dest_path, label) for every card art variant."""
    tasks: list[Task] = []
    for card in cards:
        name_slug = slug(card["name"])
        for img in card.get("card_images", []):
            image_id = img["id"]
            label = f"{name_slug}-{image_id}"
            dest = images_dir / f"{label}.jpg"
            tasks.append((image_id, dest, label))
    return tasks


def download_all(tasks: list[Task], workers: int) -> tuple[int, int]:
    total = len(tasks)
    ok = skip = fail = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(download_one, image_id, dest): (image_id, dest)
            for image_id, dest, _ in tasks
        }
        for i, future in enumerate(as_completed(futures), 1):
            image_id, dest = futures[future]
            result = future.result()
            if not result:
                fail += 1
            elif dest.stat().st_size == 0:
                dest.unlink()
                fail += 1
            else:
                ok += 1
            if i % 1000 == 0 or i == total:
                print(f"  {i}/{total}  downloaded={ok}  failed={fail}")
    return ok, fail


def save_metadata(cards: list[Card], output_dir: Path) -> None:
    meta: dict[str, dict[str, object]] = {}
    for card in cards:
        name_slug = slug(card["name"])
        for img in card.get("card_images", []):
            image_id = img["id"]
            label = f"{name_slug}-{image_id}"
            meta[label] = {
                "card_id": card["id"],
                "name": card["name"],
                "image_id": image_id,
                "type": card.get("type", ""),
                "attribute": card.get("attribute", ""),
                "race": card.get("race", ""),
            }
    out = output_dir / "metadata.json"
    with open(out, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  metadata → {out}  ({len(meta)} entries)")


def build_hf_dataset(images_dir: Path, output_dir: Path) -> Dataset:
    from datasets import Dataset, ClassLabel, Features, Image as HFImage
    from PIL import Image
    import io

    files = sorted(images_dir.glob("*.jpg"))
    print(f"Building HuggingFace dataset from {len(files)} images…")

    label_names = sorted(p.stem for p in files)
    label2id = {l: i for i, l in enumerate(label_names)}

    image_list: list[dict[str, object]] = []
    label_list: list[int] = []
    for path in files:
        try:
            img = Image.open(path).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            image_list.append({"bytes": buf.getvalue(), "path": path.name})
            label_list.append(label2id[path.stem])
        except Exception as e:
            print(f"  skip {path.name}: {e}")

    features = Features({
        "image": HFImage(),
        "label": ClassLabel(names=label_names),
    })
    ds = Dataset.from_dict(
        {"image": image_list, "label": label_list},
        features=features,
    )
    hf_path = output_dir / "hf_dataset"
    ds.save_to_disk(str(hf_path))
    print(f"  HuggingFace dataset → {hf_path}")
    return ds


def push_to_hub(ds: Dataset, hub_id: str) -> None:
    print(f"Pushing to HuggingFace Hub: {hub_id}…")
    ds.push_to_hub(hub_id)
    print("  Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ygo101 card image dataset")
    parser.add_argument("--output", default="dataset", help="Output directory (default: ./dataset)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel download workers")
    parser.add_argument("--hf", action="store_true", help="Build HuggingFace dataset on disk")
    parser.add_argument("--push", metavar="HUB_ID", help="Push to HuggingFace Hub (requires --hf + HF_TOKEN env)")
    args = parser.parse_args()

    output_dir = Path(args.output)
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    cards = fetch_cards()

    print("Saving metadata…")
    save_metadata(cards, output_dir)

    tasks = build_tasks(cards, images_dir)
    already = sum(1 for _, dest, _ in tasks if dest.exists())
    print(f"Downloading images… ({already}/{len(tasks)} already cached)")
    ok, fail = download_all(tasks, workers=args.workers)
    print(f"Download complete: {ok} ok, {fail} failed\n")

    if args.hf or args.push:
        ds = build_hf_dataset(images_dir, output_dir)
        if args.push:
            push_to_hub(ds, args.push)


if __name__ == "__main__":
    main()
