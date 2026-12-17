// Stages the browser runtime code: the bundled worker, OpenCV.js and ONNX Runtime Web.
// The demo setup and the npm package build both use it; the models are staged separately.
import {copyFile, mkdir} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';

export const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
export const modelAssets = resolve(root, 'tennis_shot_classifier/assets');
export const ortFiles = ['ort.webgpu.min.js', 'ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.asyncify.wasm'];
export const codeFiles = ['manifest.json', 'opencv.js', ...ortFiles, 'worker.js'];

const packageDir = name => resolve(root, 'node_modules', name);

export async function stageRuntimeCode(dest) {
  await mkdir(dest, {recursive: true});
  await copyFile(resolve(modelAssets, 'manifest.json'), resolve(dest, 'manifest.json'));
  await copyFile(resolve(packageDir('@techstark/opencv-js'), 'dist/opencv.js'), resolve(dest, 'opencv.js'));
  const ort = resolve(packageDir('onnxruntime-web'), 'dist');
  for (const name of ortFiles) await copyFile(resolve(ort, name), resolve(dest, name));
  await build({
    entryPoints: [resolve(root, 'demo/pipeline/fused/worker.js')],
    outfile: resolve(dest, 'worker.js'), bundle: true, format: 'iife', minify: true, logLevel: 'warning',
  });
}
