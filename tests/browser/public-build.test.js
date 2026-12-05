import assert from 'node:assert/strict';
import {mkdir, mkdtemp, readdir, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {build} from 'vite';

test('the public build excludes staged and stale model weights', async t => {
  const root = await mkdtemp(join(tmpdir(), 'tennis-public-build-'));
  t.after(() => rm(root, {recursive: true, force: true}));
  const publicDir = join(root, 'public');
  const outDir = join(root, 'dist');
  for (const dir of [publicDir, outDir]) {
    const runtime = join(dir, 'runtime', 'tennis-rnn');
    await mkdir(runtime, {recursive: true});
    await writeFile(join(runtime, 'weights.json'), '{}');
  }

  await build({
    configFile: fileURLToPath(new URL('../../vite.config.js', import.meta.url)),
    publicDir,
    build: {outDir},
    logLevel: 'silent',
  });

  const html = await readFile(join(outDir, 'index.html'), 'utf8');
  assert.match(html, /View saved CLI predictions/);
  assert.deepEqual((await readdir(outDir)).sort(), ['assets', 'index.html']);
  assert.equal(await readFile(join(publicDir, 'runtime', 'tennis-rnn', 'weights.json'), 'utf8'), '{}');
});
