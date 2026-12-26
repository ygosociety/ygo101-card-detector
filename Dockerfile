# ── deps ──────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS deps

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./

# CPU-only torch — keeps image lean (no CUDA), device auto-selected at runtime
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -e .

# ── prod ──────────────────────────────────────────────────────────────────────
FROM deps AS prod

ARG GIT_COMMIT=unknown
RUN echo "Building commit: $GIT_COMMIT"

COPY . .

# image id -> catalogue card id map (classifier labels carry image ids; alternate
# arts are not card ids). Fetched from the public card API at build time; after
# GIT_COMMIT so every build refreshes it. Non-fatal: without it the detector
# falls back to the old behaviour (card_id = image id) and /health reports
# id_map_entries: 0.
ARG YGO_CARDS_URL=https://api.ygo101.com/cards/search
RUN YGO_CARDS_URL="$YGO_CARDS_URL" python build_id_map.py --out /app/index/id_map.json \
    || echo "WARNING: id map not built; card_id falls back to the image id"

# art index for the fast path (art_hash.py): three small files of a published browser detector
# release, checked against its manifest. Non-fatal: without them every card goes to the
# classifier and /health reports art_index_entries: 0. Empty = leave them out.
ARG YGO_ART_INDEX_URL=https://cdn.ygo101.com/models/card-detector/v1.2.0-hybrid4-7a690ee
RUN [ -z "$YGO_ART_INDEX_URL" ] || python fetch_art_index.py "$YGO_ART_INDEX_URL" --out /app/index \
    || echo "WARNING: art index not copied; every card goes to the classifier"

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]

# ── dev ───────────────────────────────────────────────────────────────────────
FROM deps AS dev

EXPOSE 8001

# Code is mounted as a volume — no COPY needed
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8001", "--reload"]
