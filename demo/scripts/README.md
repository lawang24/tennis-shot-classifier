# Browser build scripts

`npm run setup` verifies and stages the fused classifier and its three ONNX trackers, OpenCV.js, ONNX Runtime Web and the browser worker in `demo/public/runtime/stroke-gru/`. The manifest records the source checkpoint, tracker hashes, class order and validation-selected decoder settings. [Export manifest](../../model/stroke_gru/browser-assets/manifest.json)

Setup also prepares the legacy Tennis RNN runtime for evaluation. Both the dev server and production build run setup automatically. Vite copies the staged runtime into `dist/runtime/` for static hosting.
