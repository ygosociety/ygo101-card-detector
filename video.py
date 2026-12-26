# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Video I/O for the detector: YouTube download (one set of yt-dlp options for the
API, the demo app and detect_youtube) and frame sampling for card scans.
"""

from __future__ import annotations
from collections.abc import Iterator, Mapping

import numpy as np


def sampled_frames(path: str, frame_step: int) -> Iterator[tuple[int, int, np.ndarray]]:
    """
    Yield (frame_idx, total_frames, frame) for every frame_step-th frame of a video.

    Skipped frames are only grabbed, not decoded, so the cost scales with the
    number of sampled frames rather than the video length.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        frame_idx = 0
        while cap.grab():
            if frame_idx % frame_step == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                yield frame_idx, total, frame
            frame_idx += 1
    finally:
        cap.release()


MAX_VIDEO_SECONDS = 3600

# ≤720p mp4, no AV1 (OpenCV builds often cannot decode it)
YOUTUBE_FORMAT = ("bestvideo[ext=mp4][height<=720][vcodec!^=av01]+bestaudio[ext=m4a]"
                  "/bestvideo[height<=720][vcodec!^=av01]+bestaudio/best[height<=720]")


def too_long(info: Mapping[str, object]) -> str | None:
    """yt-dlp match_filter: refuse videos over MAX_VIDEO_SECONDS before downloading them."""
    duration = info.get("duration")
    return "Video too long" if isinstance(duration, (int, float)) and duration > MAX_VIDEO_SECONDS else None


def download_youtube(url: str, out: str) -> None:
    """
    Download a YouTube video (≤720p mp4) to out. out must not exist yet: yt-dlp
    skips the download when its target already exists. Raises on yt-dlp errors.
    """
    import yt_dlp

    refusal: list[str] = []

    def match_filter(info: Mapping[str, object]) -> str | None:
        reason = too_long(info)
        if reason:
            refusal.append(reason)
        return reason

    ydl_opts = {
        "socket_timeout": 30,
        "match_filter": match_filter,
        "format": YOUTUBE_FORMAT,
        "outtmpl": out,
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    # yt-dlp skips a refused video without raising; say why instead of a bare "no output".
    if refusal:
        raise RuntimeError(refusal[0])
