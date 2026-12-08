// Prepare the local browser inference assets used by the demo and evaluation.
import {mkdir, copyFile, rm, readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {dirname, resolve} from 'node:path';
import {build} from 'esbuild';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const runtime = resolve(root, 'demo/public/runtime');
// Remove files staged by previous releases before Vite copies public/.
for (const name of ['tennis-worker.js', 'tennis-rnn', 'tflite', 'stroke-gru/ball.onnx']) {
  await rm(resolve(runtime, name), {recursive: true, force: true});
}

const fused = resolve(runtime, 'stroke-gru');
await mkdir(fused, {recursive: true});
const assets = resolve(root, 'model/stroke_gru/browser-assets');
const manifest = JSON.parse(await readFile(resolve(assets, 'manifest.json')));
for (const [name, sha256] of Object.entries(manifest.assets)) {
  const source = resolve(assets, name);
  if (createHash('sha256').update(await readFile(source)).digest('hex') !== sha256) {
    throw new Error(`Browser checkpoint asset failed verification: ${name}`);
  }
  await copyFile(source, resolve(fused, name));
}
await copyFile(resolve(assets, 'manifest.json'), resolve(fused, 'manifest.json'));
await copyFile(resolve(root, 'node_modules/@techstark/opencv-js/dist/opencv.js'), resolve(fused, 'opencv.js'));
const ort = resolve(root, 'node_modules/onnxruntime-web/dist');
for (const name of ['ort.webgpu.min.js', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm']) {
  await copyFile(resolve(ort, name), resolve(fused, name));
}
await build({
  entryPoints: [resolve(root, 'demo/pipeline/fused/worker.js')],
  outfile: resolve(fused, 'worker.js'), bundle: true, format: 'iife', minify: true,
});
