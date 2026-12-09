import assert from 'node:assert/strict';
import {mkdir, mkdtemp, readdir, readFile, rm, writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {build} from 'vite';

test('the public demo ships the analysis runtime and the results download', async t => {
  const outDir = await mkdtemp(join(tmpdir(), 'tennis-public-build-'));
  t.after(() => rm(outDir, {recursive: true, force: true}));
  const staged = new URL('../../demo/public/runtime/', import.meta.url);
  const runtime = join(outDir, 'runtime');
  await mkdir(runtime);
  await writeFile(join(runtime, 'obsolete.js'), 'stale');

  await build({
    configFile: fileURLToPath(new URL('../../vite.config.js', import.meta.url)),
    build: {outDir},
    logLevel: 'silent',
  });

  const html = await readFile(join(outDir, 'index.html'), 'utf8');
  assert.match(html, /Open video/);
  assert.match(html, /<select id="playing-hand">\s*<option value="right">Right-handed<\/option>\s*<option value="left">Left-handed<\/option>/);
  assert.doesNotMatch(html, /id="run"|Analyze video/);
  assert.match(html, /<button id="download-results" type="button" disabled>Download results<\/button>/);
  assert.match(html, /Show features/);
  assert.match(html, /Detected shots/);
  assert.deepEqual(await readdir(runtime), ['stroke-gru']);
  const fused = join(runtime, 'stroke-gru');
  const manifest = JSON.parse(await readFile(join(fused, 'manifest.json')));
  assert.deepEqual(manifest.classes, ['forehand', 'backhand', 'serve', 'no_shot']);
  for (const name of ['classifier', 'pose', 'pose-strip', 'grid', 'racket']) {
    const filename = name + '.onnx';
    const digest = createHash('sha256').update(await readFile(join(fused, filename))).digest('hex');
    assert.equal(digest, manifest.assets[filename]);
  }
  for (const asset of ['stroke-gru/worker.js', 'stroke-gru/opencv.js', 'stroke-gru/ort.webgpu.min.js',
    'stroke-gru/ort-wasm-simd-threaded.asyncify.mjs', 'stroke-gru/ort-wasm-simd-threaded.asyncify.wasm']) {
    assert.deepEqual(await readFile(join(runtime, asset)), await readFile(new URL(asset, staged)));
  }
  await assert.rejects(readFile(join(runtime, 'obsolete.js')), {code: 'ENOENT'});
});
