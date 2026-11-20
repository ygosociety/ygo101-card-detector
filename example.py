# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import cv2
from detector import detect

# ── Image detection ───────────────────────────────────────────────────────────

result = detect("screenshot.png")

cv2.imwrite("output.png", cv2.cvtColor(result["image"], cv2.COLOR_RGB2BGR))
print("Annotated image saved to output.png")

if not result["cards"]:
    print("No cards detected.")
else:
    for card in result["cards"]:
        print(f"[{card['box']}] {card['name']}  {card['conf']:.1f}%")
        for p in card["top_k"]:
            print(f"      {p['conf']:.1f}%  {p['name']}")


# ── YouTube detection (module) ────────────────────────────────────────────────

from detector import CardSummary, detect_youtube

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  # replace with your video

def on_progress(progress: float, cards: list[CardSummary]) -> None:
    print(f"  {progress*100:.0f}%  —  {len(cards)} unique card(s) found", end="\r")

cards = detect_youtube(URL, frame_step=30, on_progress=on_progress)
print()

print(f"\nCards found in video ({len(cards)} unique):")
for found in cards:
    print(f"  {found['name']}  {found['conf']:.1f}%")
