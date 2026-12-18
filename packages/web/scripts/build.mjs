// Builds the npm package: the browser library in dist/ and the runtime code in runtime/.
// The models are not packed; install-runtime downloads them from the commit that released them.
import {execFileSync} from 'node:child_process';
import {copyFile, mkdir, readFile, rm, writeFile} from 'node:fs/promises';
import {dirname, relative, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {build} from 'esbuild';
import {modelAssets, root, stageRuntimeCode} from '../../../demo/scripts/runtime-files.mjs';

const pkg = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const git = (...args) => execFileSync('git', args, {cwd: root, encoding: 'utf8'}).trim();

// The default download location is the released model files at a pushed, immutable commit.
function modelBaseUrl() {
  if (process.env.TENNIS_MODELS_URL) return process.env.TENNIS_MODELS_URL;
  const path = relative(root, modelAssets);
  if (git('status', '--porcelain', '--', path)) {
    throw new Error(`${path} has uncommitted changes. Commit and push the release, or set TENNIS_MODELS_URL.`);
  }
  const commit = git('log', '-1', '--format=%H', '--', path);
  try {
    git('merge-base', '--is-ancestor', commit, 'origin/main');
  } catch {
    throw new Error(`The model release commit ${commit} is not on origin/main. Push it, or set TENNIS_MODELS_URL.`);
  }
  const remote = git('remote', 'get-url', 'origin').match(/github\.com[:/](.+?)(?:\.git)?$/)?.[1];
  if (!remote) throw new Error('origin is not a GitHub repository. Set TENNIS_MODELS_URL.');
  return `https://raw.githubusercontent.com/${remote}/${commit}/${path}/`;
}

await rm(resolve(pkg, 'dist'), {recursive: true, force: true});
await rm(resolve(pkg, 'runtime'), {recursive: true, force: true});
await build({
  entryPoints: [resolve(pkg, 'src/index.js')],
  outfile: resolve(pkg, 'dist/index.js'),
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  external: ['mediabunny'], logLevel: 'warning',
});
await copyFile(resolve(pkg, 'src/index.d.ts'), resolve(pkg, 'dist/index.d.ts'));
await stageRuntimeCode(resolve(pkg, 'runtime'));
await writeFile(resolve(pkg, 'runtime/model-source.json'), JSON.stringify({baseUrl: modelBaseUrl()}, null, 2) + '\n');
// The code is MIT; install-runtime downloads the AGPL-3.0 pose and racket models, so ship their notices.
await copyFile(resolve(root, 'LICENSE'), resolve(pkg, 'LICENSE'));
await copyFile(resolve(root, 'THIRD_PARTY_NOTICES.md'), resolve(pkg, 'THIRD_PARTY_NOTICES.md'));
await mkdir(resolve(pkg, 'LICENSES'), {recursive: true});
await copyFile(resolve(root, 'LICENSES/AGPL-3.0.txt'), resolve(pkg, 'LICENSES/AGPL-3.0.txt'));
// The bundled pipeline must use the mediabunny version the demo was validated with.
const demoDeps = JSON.parse(await readFile(resolve(root, 'package.json'))).dependencies;
const ownDeps = JSON.parse(await readFile(resolve(pkg, 'package.json'))).dependencies;
if (ownDeps.mediabunny !== demoDeps.mediabunny) {
  throw new Error(`packages/web pins mediabunny ${ownDeps.mediabunny}, the demo ${demoDeps.mediabunny}.`);
}
console.log('Built packages/web: dist/ and runtime/');
