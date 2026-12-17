import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {createHash} from 'node:crypto';
import {cp, mkdtemp, readdir, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {detectEvents} from '../../demo/events/events.js';
import {detectOptions} from '../../demo/pipeline/fused/config.js';

const run = promisify(execFile);
const pkg = fileURLToPath(new URL('../../packages/web/', import.meta.url));
const models = fileURLToPath(new URL('../../tennis_shot_classifier/assets/', import.meta.url));
const manifest = JSON.parse(await readFile(join(models, 'manifest.json')));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
// CI checkouts are shallow, so the build is pointed at the models instead of finding their commit.
const built = run(process.execPath, ['scripts/build.mjs'], {
  cwd: pkg, env: {...process.env, TENNIS_MODELS_URL: 'https://models.invalid/stroke-gru/'},
});

test('the package exposes the released model and the shared stroke detector', async () => {
  await built;
  const lib = await import(new URL('../../packages/web/dist/index.js', import.meta.url));
  assert.deepEqual(Object.keys(lib).sort(), ['analyzeVideo', 'detectStrokes', 'model', 'preloadRuntime', 'releaseRuntime']);
  assert.deepEqual(lib.model, {
    name: manifest.model, checkpoint: manifest.checkpoint_sha256, classes: manifest.classes,
    threshold: manifest.threshold, minGap: manifest.minGap,
  });
  const samples = [0.5, 0.6, 0.7, 2.5, 2.6, 4].map((time, i) => ({
    time, scores: [[0.97, 0.01, 0.01, 0.01], [0.99, 0, 0, 0.01], [0.96, 0.02, 0.01, 0.01],
      [0.01, 0.98, 0, 0.01], [0.02, 0.9, 0, 0.08], [0, 0, 0.02, 0.98]][i],
  }));
  assert.deepEqual(lib.detectStrokes(samples, 5), detectEvents(samples, 5, manifest.classes, detectOptions));
  assert.equal(lib.detectStrokes(samples, 5).length, 2);
  assert.equal(lib.detectStrokes(samples, 5, {threshold: 0.995}).length, 0);
  await assert.rejects(lib.analyzeVideo(new Blob([]), {}), /runtimeUrl/);
  await assert.rejects(lib.analyzeVideo(new Blob([]), {runtimeUrl: '/runtime/'}), /runs in a browser page/);
});

test('install-runtime stages the runtime and verifies every model', async t => {
  await built;
  const dest = await mkdtemp(join(tmpdir(), 'tennis-npm-runtime-'));
  t.after(() => rm(dest, {recursive: true, force: true}));
  const bin = join(pkg, 'bin/tennis-shot-classifier.mjs');
  const first = await run(process.execPath, [bin, 'install-runtime', dest, '--models-dir', models]);
  assert.match(first.stdout, /Installed the tennis-shot-classifier runtime/);
  const runtime = join(pkg, 'runtime');
  const expected = [...(await readdir(runtime)).filter(name => name !== 'model-source.json'), ...Object.keys(manifest.assets)];
  assert.deepEqual((await readdir(dest)).sort(), expected.sort());
  for (const [name, digest] of Object.entries(manifest.assets)) assert.equal(sha256(await readFile(join(dest, name))), digest);
  assert.deepEqual(await readFile(join(dest, 'worker.js')), await readFile(join(runtime, 'worker.js')));
  assert.deepEqual(JSON.parse(await readFile(join(runtime, 'model-source.json'))), {baseUrl: 'https://models.invalid/stroke-gru/'});

  const again = await run(process.execPath, [bin, 'install-runtime', dest]);
  assert.equal(again.stdout.match(/already installed/g).length, Object.keys(manifest.assets).length);

  // A model that fails its checksum is refused and the installed copy is kept.
  const bad = await mkdtemp(join(tmpdir(), 'tennis-npm-models-'));
  t.after(() => rm(bad, {recursive: true, force: true}));
  await cp(models, bad, {recursive: true});
  await writeFile(join(bad, 'classifier.onnx'), 'not a model');
  await assert.rejects(run(process.execPath, [bin, 'install-runtime', dest, '--models-dir', bad, '--force']),
    {stderr: /classifier\.onnx failed verification/});
  assert.equal(sha256(await readFile(join(dest, 'classifier.onnx'))), manifest.assets['classifier.onnx']);
  assert.ok(!(await readdir(dest)).some(name => name.endsWith('.partial')));
});

test('the published files hold the library and runtime code but no models', async () => {
  await built;
  const {stdout} = await run('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {cwd: pkg});
  const files = JSON.parse(stdout)[0].files.map(({path}) => path).sort();
  assert.deepEqual(files, [
    'LICENSE', 'LICENSES/AGPL-3.0.txt', 'README.md', 'THIRD_PARTY_NOTICES.md', 'bin/tennis-shot-classifier.mjs', 'dist/index.d.ts', 'dist/index.js', 'package.json',
    'runtime/manifest.json', 'runtime/model-source.json', 'runtime/opencv.js',
    'runtime/ort-wasm-simd-threaded.asyncify.mjs', 'runtime/ort-wasm-simd-threaded.asyncify.wasm',
    'runtime/ort.webgpu.min.js', 'runtime/worker.js',
  ]);
});
