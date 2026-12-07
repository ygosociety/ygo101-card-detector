// SPDX-License-Identifier: AGPL-3.0-or-later
// postMessage contract between a page and the card-detector worker. This JSON shape is the
// only interface between the two programs; the page bundles none of this module's code.

export const PROTOCOL_VERSION = 1;

/** manifest.json next to the model files: https://<cdn>/models/card-detector/<version>/manifest.json */
export interface Manifest {
  version: string; // detector tag + model revision, e.g. "v1.1.0-7a690ee"
  source: string; // Corresponding Source (AGPL-3.0 section 6), the repo at this tag
  license: "AGPL-3.0-or-later";
  files: Record<"yolo" | "vit" | "labels" | "idMap", ManifestFile> &
    // the hybrid worker (art hash + ViT on ambiguous cards) also needs the art-hash index
    Partial<Record<"hashBin" | "hashMeta", ManifestFile>>;
}

export interface ManifestFile {
  path: string;
  bytes: number;
  sha256: string;
}

export type Backend = "webgpu" | "wasm";

export type ToWorker =
  | { type: "init"; v: typeof PROTOCOL_VERSION; baseUrl: string; manifest: Manifest; backend: Backend; ortWasmBase: string }
  | { type: "detect"; id: number; image: ImageBitmap }
  | { type: "dispose" };

export interface DetectedCard {
  box: number;
  name: string;
  card_id: number | null;
  image_id: number | null;
  conf: number; // 0-100
  box_px: number;
  corners: [number, number][];
  resolved: boolean;
}

export type FromWorker =
  | { type: "progress"; loaded: number; total: number }
  | { type: "ready"; backend: Backend; warmupMs: number }
  | { type: "result"; id: number; cards: DetectedCard[]; ms: number }
  | { type: "error"; id?: number; stage: "init" | "download" | "hash" | "session" | "detect"; message: string };
