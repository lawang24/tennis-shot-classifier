# Development

Run these commands from the repository root. Python 3.10–3.12 and uv are used for
the model. The browser workflows also use Node.js and npm.

```sh
uv sync --locked
npm ci
npm run setup
npm run test:all
npm run build
```

`npm run setup` verifies the four ONNX files against the fused model manifest
and stages the worker, OpenCV.js and ONNX Runtime Web. It also prepares the legacy Tennis RNN assets used by diagnostics. Both `npm run dev` and `npm run build`
run setup automatically. The build includes those assets in `dist/` for static
hosting. Use `npm run preview` to analyze a video or review saved CLI predictions
with the production build.

For evaluation use the [held-out tests](../model/training/README.md#training-runs).
For new Sol passes use the [source labeling guide](data-collection.md).
The [data guide](local-data.md) describes the ignored local datasets.

The static build includes the fused GRU, YOLO26s pose, TrackNet ball and YOLO26n segmentation weights. Inference runs in a browser worker using same-origin assets. To regenerate the ONNX files with the original local training run and tracker snapshot, run `python -m model.stroke_gru.export_browser` in the tracker environment with ONNX installed. The exporter checks the source checkpoint and tracker hashes before conversion. [Source paths and export settings](../model/stroke_gru/export_browser.py)
