# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import cv2
import numpy as np
import streamlit as st
import tempfile, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import detector
import video

USING_INDEX = detector.using_index()
CONF_HI, CONF_LO = (70, 50) if USING_INDEX else (15, 3)

def conf_color(conf: float) -> str:
    return "🟢" if conf > CONF_HI else "🟡" if conf > CONF_LO else "🔴"


st.set_page_config(page_title="ygo-card-detector", layout="wide")
st.title("🎴 Yu-Gi-Oh! Card Detector")
if USING_INDEX:
    st.caption("Classifier: ygo101 nearest-neighbor index · YOLO: HichTala/draw2")
else:
    st.caption("Model: [HichTala/draw2](https://huggingface.co/HichTala/draw2) · 13,979 cards from YGOPRODeck")


@st.cache_resource(show_spinner="Loading models (first run only)…")
def load() -> None:
    detector.load()


def process_video(video_path: str, top_k: int, frame_step: int) -> None:
    progress = st.progress(0)
    frame_placeholder = st.empty()
    all_seen: dict[str, detector.Card] = {}

    for frame_idx, total, frame in video.sampled_frames(video_path, frame_step):
        if frame_idx == 0:
            st.caption(f"{total} frames — processing every {frame_step}th")
        result = detector.detect(frame, top_k=top_k)
        frame_placeholder.image(result["image"], caption=f"Frame {frame_idx}", use_container_width=True)
        detector.keep_best(all_seen, result["cards"])
        progress.progress(min(frame_idx / total, 1.0))

    progress.progress(1.0)

    st.subheader(f"Cards seen ({len(all_seen)} unique)")
    if all_seen:
        sorted_cards = sorted(all_seen.values(), key=lambda d: d["conf"], reverse=True)
        cols = st.columns(min(len(sorted_cards), 4))
        for i, card in enumerate(sorted_cards):
            with cols[i % 4]:
                st.image(card["crop"], use_container_width=True)
                st.markdown(f"**{card['name']}**  \n{conf_color(card['conf'])} {card['conf']:.1f}%")


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    classifier_info = (
        "**ygo101 index** — nearest-neighbor cosine similarity\n🟢 >70% · 🟡 >50% · 🔴 <50%"
        if USING_INDEX else
        "**HichTala/draw2** ViT — trained on YGOPRODeck scans\n🟢 >15% · 🟡 >3% · 🔴 <3%\n\nRun `build_index.py` to switch."
    )
    st.markdown(f"""
**Pipeline**
1. YOLO v11 detects oriented bounding boxes
2. Each crop is perspective-warped to 224×224
3. Classifier identifies the card

**Classifier**
{classifier_info}

**Video / YouTube**
Frame-step slider controls speed vs coverage.
    """)
    top_k = st.slider("Top-K predictions per card", 3, 10, 5)

load()

# ── tabs ──────────────────────────────────────────────────────────────────────
tab_img, tab_vid, tab_yt = st.tabs(["🖼 Image", "🎬 Video file", "▶️ YouTube"])

# ── IMAGE ─────────────────────────────────────────────────────────────────────
with tab_img:
    uploaded = st.file_uploader("Upload a screenshot", type=["jpg", "jpeg", "png", "webp", "bmp"])

    bgr: np.ndarray | None = None
    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error("Could not decode the uploaded image.")

    if bgr is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)

        with st.spinner("Running detection…"):
            result = detector.detect(bgr, top_k=top_k)

        with col2:
            st.image(result["image"], caption="Annotated", use_container_width=True)

        st.divider()
        cards = result["cards"]
        st.subheader(f"{len(cards)} card(s) detected")

        if cards:
            cols = st.columns(min(len(cards), 4))
            for i, card in enumerate(cards):
                with cols[i % 4]:
                    st.image(card["crop"], caption=f"Card {card['box']}", use_container_width=True)
                    st.markdown(f"**{card['name']}**  \n{conf_color(card['conf'])} {card['conf']:.1f}%")
                    with st.expander("Top predictions"):
                        for p in card["top_k"]:
                            bar = int(p["conf"] / 100 * 20)
                            st.text(f"{'█'*bar}{'░'*(20-bar)}  {p['conf']:.1f}%  {p['name']}")

# ── VIDEO FILE ────────────────────────────────────────────────────────────────
with tab_vid:
    vid_file = st.file_uploader("Upload a video clip", type=["mp4", "avi", "mov", "mkv", "webm"], key="vid")
    frame_step = st.slider("Process every N frames", 1, 30, 10, key="vid_step")

    if vid_file:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(vid_file.read())
            tmp_path = tmp.name
        try:
            process_video(tmp_path, top_k, frame_step)
        finally:
            os.unlink(tmp_path)

# ── YOUTUBE ───────────────────────────────────────────────────────────────────
with tab_yt:
    yt_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")
    frame_step_yt = st.slider("Process every N frames", 1, 60, 15, key="yt_step")

    if yt_url and st.button("Download & Analyse"):
        # A private temp dir (instead of a predictable, racy temp file name) that is removed
        # with everything yt-dlp wrote into it, including partial downloads.
        with tempfile.TemporaryDirectory(prefix="ygo-yt-") as tmp_dir:
            out_path = os.path.join(tmp_dir, "video.mp4")
            downloaded = False
            with st.spinner("Downloading video (≤720p)…"):
                try:
                    video.download_youtube(yt_url, out_path)
                    downloaded = True
                except Exception as e:
                    st.error(f"Download failed: {e}")

            if downloaded and os.path.exists(out_path):
                process_video(out_path, top_k, frame_step_yt)
