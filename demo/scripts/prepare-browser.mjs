// Prepare the local browser inference assets used by the demo and evaluation.
import {mkdir, copyFile, readdir, readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
import {dirname, resolve} from 'node:path';
import {spawnSync} from 'node:child_process';
import {build} from 'esbuild';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const runtime = resolve(root, 'demo/public/runtime');
const prepared = spawnSync('uv', ['run', '--locked', 'python', '-m', 'model.tennis_rnn.export'], {cwd: root, stdio: 'inherit'});
if (prepared.error || prepared.status !== 0) throw new Error('Model setup failed. Install uv, then run uv sync --locked.');
const tflite = resolve(root, 'node_modules/@tensorflow/tfjs-tflite/wasm');
await mkdir(resolve(runtime, 'tflite'), {recursive: true});
for (const name of await readdir(tflite)) {
  if (/\.(wasm|js)$/.test(name)) await copyFile(resolve(tflite, name), resolve(runtime, 'tflite', name));
}
await mkdir(resolve(runtime, 'tennis-rnn'), {recursive: true});
for (const name of ['weights.json', 'movenet.tflite']) {
  await copyFile(resolve(root, 'benchmarks/tennis-rnn', name), resolve(runtime, 'tennis-rnn', name));
}
await build({
  entryPoints: [resolve(root, 'demo/pipeline/tennis.worker.js')],
  outfile: resolve(runtime, 'tennis-worker.js'), bundle: true, format: 'iife', minify: true,
});
console.log('Tennis RNN browser assets are ready.');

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
