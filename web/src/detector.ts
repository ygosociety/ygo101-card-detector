// SPDX-License-Identifier: AGPL-3.0-or-later
// ygo101 card detector, browser port: runs the two ONNX models with onnxruntime-web.
// Same steps and thresholds as detector.detect() on the server.
import type { InferenceSession, Tensor } from "onnxruntime-web";
import {
  CROP,
  IMGSZ,
  IdMap,
  MIN_RESOLVE_CONF,
  ROTATION_RETRY_CONF,
  SMALL_BOX_BLUR,
  SMALL_BOX_PX,
  corners,
  decodeObb,
  gaussBlur,
  letterbox,
  parseLabel,
  resolveFloor,
  rotate,
  top1,
  vitInput,
  warp,
  type Rgb,
} from "./postprocess.ts";
import type { DetectedCard } from "./protocol.ts";

/** Crops per ViT run (the server uses 32; smaller keeps peak memory down on phones). */
export const DEFAULT_BATCH = 8;

type Ort = typeof import("onnxruntime-web");

export class CardDetector {
  // Plain fields (no parameter properties): the tests run this file with Node's type stripping.
  private readonly ort: Ort;
  private readonly yolo: InferenceSession;
  private readonly vit: InferenceSession;
  private readonly labels: string[];
  private readonly idMap: IdMap;
  private readonly batch: number;

  constructor(ort: Ort, yolo: InferenceSession, vit: InferenceSession, labels: string[], idMap: IdMap, batch = DEFAULT_BATCH) {
    this.ort = ort;
    this.yolo = yolo;
    this.vit = vit;
    this.labels = labels;
    this.idMap = idMap;
    this.batch = batch;
  }

  private async classify(crops: Uint8Array[]): Promise<{ p: number; idx: number }[]> {
    const res: { p: number; idx: number }[] = [];
    for (let i = 0; i < crops.length; i += this.batch) {
      const chunk = crops.slice(i, i + this.batch);
      const x = new this.ort.Tensor("float32", vitInput(chunk), [chunk.length, 3, CROP, CROP]);
      const out = (await this.vit.run({ pixel_values: x })).logits as Tensor;
      res.push(...top1(out.data as Float32Array, chunk.length, this.labels.length));
      x.dispose?.();
      out.dispose?.();
    }
    return res;
  }

  /** `resized` lets the caller pass a letterbox-size copy made by the GPU (OffscreenCanvas). */
  async detect(img: Rgb, resized?: Rgb): Promise<DetectedCard[]> {
    const lb = letterbox(img, resized);
    const x = new this.ort.Tensor("float32", lb.tensor, [1, 3, IMGSZ, IMGSZ]);
    const out = (await this.yolo.run({ images: x })).output0 as Tensor;
    const boxes = decodeObb(out.data as Float32Array, out.dims[2], lb);
    x.dispose?.();
    out.dispose?.();
    const heights = boxes.map((b) => Math.max(b.w, b.h));
    const crops = boxes.map((b, i) => {
      const c = warp(img, corners(b));
      return heights[i] < SMALL_BOX_PX ? gaussBlur(c, SMALL_BOX_BLUR) : c;
    });
    const best = await this.classify(crops);
    const retry = best.flatMap((b, i) => (b.p * 100 < resolveFloor(ROTATION_RETRY_CONF, heights[i]) ? [i] : []));
    if (retry.length) {
      const ks = [1, 2, 3] as const;
      const rotated = retry.flatMap((i) => ks.map((k) => rotate(crops[i], k)));
      const pr = await this.classify(rotated);
      retry.forEach((i, j) => {
        for (let k = 0; k < 3; k++) if (pr[j * 3 + k].p > best[i].p) best[i] = pr[j * 3 + k];
      });
    }
    return best.map(({ p, idx }, i) => {
      const [name, imageId] = parseLabel(this.labels[idx]);
      const cardId = this.idMap.cardId(imageId);
      const conf = p * 100;
      return {
        box: i + 1,
        name,
        card_id: cardId,
        image_id: imageId,
        conf,
        box_px: heights[i],
        corners: corners(boxes[i]),
        resolved: cardId !== null && cardId > 0 && conf >= resolveFloor(MIN_RESOLVE_CONF, heights[i]),
      };
    });
  }
}
