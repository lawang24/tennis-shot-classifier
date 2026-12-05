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

`npm run setup` verifies the pinned models, exports numeric browser weights, and
prepares the worker and local WASM assets. `npm run dev` runs setup automatically
and starts the demo with live analysis.

`npm run build` creates the public viewer in `dist/` using only Node.js
dependencies. It excludes the local inference runtime even after setup has
populated `demo/public/runtime/`. Use `npm run preview` to review the public build
with a video and its saved CLI predictions.

For evaluation use the [held-out tests](../model/training/README.md#training-runs).
For new Sol passes use the [source labeling guide](data-collection.md).
The [data guide](local-data.md) describes the ignored local datasets.
