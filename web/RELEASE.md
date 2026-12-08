# Publishing a web detector release (CDN folder)

One versioned folder per release, e.g. `models/card-detector/<version>/` on the ygo101 CDN.
Files never change once published, because the CDN serves them as immutable.

Required files (all of them, or the worker fails at session start):
- `card-detector-hybrid.worker.js`: `npm run build` (dist/).
- `manifest.json`: version, licence, and the model/index files with byte sizes and sha256.
- The model and index files named in the manifest: `ygo_yolo.onnx`, the ViT `.onnx`, `labels.json`, `id_map.json`, `idx.bin`, `idx.json`.
- onnxruntime-web, from the SAME version as `peerDependencies` (dist/):
  - `ort.webgpu.bundle.min.mjs`;
  - `ort-wasm-simd-threaded.asyncify.mjs` and `.wasm`: 1.31's WebGPU bundle loads these (found missing in prod on 2026-12-08);
  - `ort-wasm-simd-threaded.jsep.mjs` and `.wasm`.
- `LICENSE` and `NOTICE` (AGPL-3.0; draw2 / Ultralytics / ViT attributions).
- `SHA256SUMS` over all of the above; check it on the host after upload.

Check before switching anything on: in a browser on the site's origin, start the worker with `init` and expect `ready`.
A missing file shows up as "no available backend found ... Failed to fetch dynamically imported module".

## Fixing the worker of a published version

The CDN serves the folder as immutable for a year, so a fixed worker never replaces
`card-detector-hybrid.worker.js` in place: browsers that cached it would keep the old one.
Build it (`npm run build`), upload it to the SAME folder under a new name
(`card-detector-hybrid.r<N>.worker.js`), add its line to `SHA256SUMS`, and point the site at
the new name. `manifest.json` does not list the worker and stays as it is: its `version` names
the Cache Storage `card-detector-<version>`, so the model files people already have are kept.
- r2 (item 57): cached files are not written again, a cached file is hashed only when its
  "verified" marker is missing, a changed or wrong-size cached file is downloaded again.
