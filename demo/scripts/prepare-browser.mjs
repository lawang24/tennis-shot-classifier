// Prepare the local browser inference assets used by the demo and evaluation.
import {copyFile, readFile, rm} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {modelAssets, root, stageRuntimeCode} from './runtime-files.mjs';

const runtime = resolve(root, 'demo/public/runtime');
// Remove files staged by previous releases before Vite copies public/.
for (const name of ['tennis-worker.js', 'tennis-rnn', 'tflite', 'stroke-gru/ball.onnx']) {
  await rm(resolve(runtime, name), {recursive: true, force: true});
}

const fused = resolve(runtime, 'stroke-gru');
const manifest = JSON.parse(await readFile(resolve(modelAssets, 'manifest.json')));
await stageRuntimeCode(fused);
for (const [name, sha256] of Object.entries(manifest.assets)) {
  const source = resolve(modelAssets, name);
  if (createHash('sha256').update(await readFile(source)).digest('hex') !== sha256) {
    throw new Error(`Browser checkpoint asset failed verification: ${name}`);
  }
  await copyFile(source, resolve(fused, name));
}
