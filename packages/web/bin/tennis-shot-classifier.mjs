#!/usr/bin/env node
// Installs the browser runtime (worker, OpenCV.js, ONNX Runtime Web) and the verified model files
// into a folder that your web app serves, such as public/tennis-shot-classifier/.
import {createHash} from 'node:crypto';
import {realpathSync} from 'node:fs';
import {copyFile, mkdir, readdir, readFile, rename, writeFile} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const runtime = resolve(dirname(fileURLToPath(import.meta.url)), '../runtime');
const usage = `Usage: tennis-shot-classifier install-runtime <folder> [options]

Copies the analysis runtime into <folder> and downloads the five ONNX models (about 125 MB),
checking each against the release manifest. Serve <folder> from the same origin as your page
and pass its URL to analyzeVideo as runtimeUrl.

Options:
  --models-dir <dir>   Copy the models from a local folder instead of downloading them
  --models-url <url>   Download the models from another base URL
  --force              Replace models that are already installed and verified
  -h, --help           Show this help`;

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const readIfPresent = path => readFile(path).catch(error => (error.code === 'ENOENT' ? null : Promise.reject(error)));

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Download failed (${response.status} ${response.statusText}): ${url}`);
  return Buffer.from(await response.arrayBuffer());
}

export async function installRuntime(folder, {modelsDir, modelsUrl, force = false, log = console.log} = {}) {
  const dest = resolve(folder);
  const manifest = JSON.parse(await readFile(join(runtime, 'manifest.json')));
  const {baseUrl} = JSON.parse(await readFile(join(runtime, 'model-source.json')));
  await mkdir(dest, {recursive: true});
  for (const name of await readdir(runtime)) {
    if (name !== 'model-source.json') await copyFile(join(runtime, name), join(dest, name));
  }
  const base = (modelsUrl ?? baseUrl).replace(/\/?$/, '/');
  for (const [name, expected] of Object.entries(manifest.assets)) {
    const target = join(dest, name);
    if (!force && sha256((await readIfPresent(target)) ?? '') === expected) {
      log(`${name}: already installed`);
      continue;
    }
    const source = modelsDir ? join(resolve(modelsDir), name) : new URL(name, base).href;
    log(`${name}: ${modelsDir ? 'copying from' : 'downloading'} ${source}`);
    const bytes = modelsDir ? await readFile(source) : await download(source);
    const actual = sha256(bytes);
    if (actual !== expected) {
      throw new Error(`${name} failed verification: expected SHA-256 ${expected}, got ${actual}.`);
    }
    // Write beside the target first, so an interrupted install never leaves a partial model.
    await writeFile(target + '.partial', bytes);
    await rename(target + '.partial', target);
  }
  return dest;
}

async function main(argv) {
  const [command, ...rest] = argv;
  if (!command || command === '-h' || command === '--help') return console.log(usage);
  if (command !== 'install-runtime') throw new Error(`Unknown command: ${command}\n\n${usage}`);
  const options = {};
  let folder;
  for (let i = 0; i < rest.length; i++) {
    const arg = rest[i];
    if (arg === '--force') options.force = true;
    else if (arg === '--models-dir' || arg === '--models-url') {
      if (!rest[i + 1]) throw new Error(`${arg} needs a value.`);
      options[arg === '--models-dir' ? 'modelsDir' : 'modelsUrl'] = rest[++i];
    } else if (arg === '-h' || arg === '--help') return console.log(usage);
    else if (!folder && !arg.startsWith('-')) folder = arg;
    else throw new Error(`Unexpected argument: ${arg}\n\n${usage}`);
  }
  if (!folder) throw new Error(`Name the folder to install into.\n\n${usage}`);
  const dest = await installRuntime(folder, options);
  console.log(`Installed the tennis-shot-classifier runtime in ${dest}`);
  console.log('pose.onnx, pose-strip.onnx and racket.onnx are Ultralytics YOLO models under AGPL-3.0. See THIRD_PARTY_NOTICES.md in this package.');
}

// npm links bins through node_modules/.bin, so compare real paths.
if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) {
  main(process.argv.slice(2)).catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
