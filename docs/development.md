# Development

Run these commands from the repository root. Python 3.10 or newer and uv are used for
the model. The browser workflows also use Node.js and npm.

```sh
uv sync --locked
npm ci
npm run setup
npm run test:all
npm run build
```

`npm run setup` verifies the four ONNX files against the fused model manifest
and stages the worker, OpenCV.js and ONNX Runtime Web. Both `npm run dev` and `npm run build`
run setup automatically. The build includes those assets in `dist/` for static
hosting. Use `npm run preview` to analyze a video and download the resulting predictions
with the production build.

For evaluation use the [held-out tests](../model/training/README.md#training-runs).
For new Sol passes use the [source labeling guide](data-collection.md).
The [data guide](local-data.md) describes the ignored local datasets.

The static build includes the fused GRU, YOLO26s pose, GridTrackNet ball and YOLO26n segmentation weights. Inference runs in a browser worker using same-origin assets. `grid.onnx` is copied unchanged from the [GridTrackNet experiment](../model/experiments/2026-12-06-gridtracknet-retrain.md). `classifier.onnx` is the December 3 export with the December 6 weights written in by [`reweight_classifier.py`](../model/stroke_gru/reweight_classifier.py), which needs no torch; its docstring has the exact command. Pose and racket graphs come from `python -m model.stroke_gru.export_browser`, run in the tracker environment with ONNX installed. That exporter checks the source checkpoint and tracker hashes before conversion. [Source paths and export settings](../model/stroke_gru/export_browser.py)
