# Browser build scripts

`npm run setup` invokes `prepare-browser.mjs` to export the pinned Tennis RNN
weights, bundle the browser worker, and stage model and WASM assets for local
development. The public build skips setup and excludes these runtime files.
