import manifest from '../../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};
import {detectEvents} from '../../events/events.js';
import {waitForMedia} from '../media.js';
import {nativeFrames, sourceDuration, VideoReadError} from './source.js';
import {detectOptions} from './config.js';

// One spare worker loads OpenCV and the ONNX sessions before a video is chosen.
// Each worker runs a single analysis, so every run starts from fresh tracker state.
let spare,
  running = 0;

function runtimeBase(assetBase) {
  return new URL('runtime/stroke-gru/', new URL(assetBase, location.href)).href;
}

export function prepareRuntime(assetBase) {
  if (spare || running) return;
  const base = runtimeBase(assetBase);
  const worker = new Worker(base + 'worker.js');
  const prepared = {base, worker, failed: false};
  // A script error fires before a run attaches its handlers, so start that run on a new worker.
  worker.addEventListener('error', () => { prepared.failed = true; }, {once: true});
  worker.postMessage({type: 'load', base});
  spare = prepared;
}

function takeWorker(base) {
  const prepared = spare;
  spare = undefined;
  if (prepared?.base === base && !prepared.failed) return prepared.worker;
  prepared?.worker.terminate();
  return new Worker(base + 'worker.js');
}

export async function analyzeVideo(url, options, signal, progress) {
  try {
    return await analyzeAttempt(url, options, signal, progress, true);
  } catch (error) {
    if (!(error instanceof VideoReadError) || signal.aborted) throw error;
    // A new worker starts with clean temporal state if a stream stops decoding.
    return analyzeAttempt(url, options, signal, progress, false);
  }
}

async function analyzeAttempt(url, options, signal, progress, useWebCodecs) {
  const base = runtimeBase(options.assetBase);
  const worker = takeWorker(base);
  running++;
  const samples = [],
    poses = [];
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  video.playsInline = true;
  let rejectPending;
  const abort = () => {
    worker.terminate();
    rejectPending?.(new DOMException('Canceled', 'AbortError'));
  };
  signal.addEventListener('abort', abort, {once: true});
  function ask(message, transfer = []) {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
      rejectPending = reject;
      worker.onerror = (e) => reject(new Error(e.message || 'Could not load the fused tracker runtime.'));
      worker.onmessage = ({data}) => (data.error ? reject(new Error(data.error)) : resolve(data.results));
      worker.postMessage(message, transfer);
    });
  }
  let processed = 0,
    duration = 0;
  function collect(results) {
    for (const {prediction, ...observation} of results) {
      poses.push(observation);
      if (prediction) samples.push(prediction);
      processed++;
    }
    if (results.length && (processed % 5 < results.length || processed >= Math.round(duration * 30))) {
      const time = poses.at(-1).time;
      progress(
        `Stroke GRU · ${Math.round(time)} of ${Math.round(duration)} seconds analyzed`,
        Math.min(100, (processed * 100) / (duration * 30)),
        {samples, poses, time, duration},
      );
    }
  }
  try {
    progress(
      useWebCodecs
        ? 'Loading the fused stroke model and trackers…'
        : 'Retrying with the browser’s compatibility reader…',
      0,
      {samples, poses, time: 0, duration: 0},
    );
    // iOS WebKit never buffers frame data for a paused, detached video, so
    // 'loadeddata' would not fire there. Metadata is enough for the duration.
    await waitForMedia(video, 'loadedmetadata', signal, () => {
      video.src = url;
    });
    duration = await sourceDuration(options.blob, video);
    await ask({type: 'init', base, mirrored: options.mirrored, leftHanded: options.leftHanded});
    progress('Tracking the player, ball and racket…', 0, {samples, poses, time: 0, duration});
    let emitted = 0;
    for await (const frame of nativeFrames(options.blob, video, duration, signal, useWebCodecs)) {
      // Copy the frame for the on-page preview before the bitmap is transferred to the worker.
      if (frame.repetitions > 0) options.preview?.(frame.bitmap, emitted / 30);
      emitted += frame.repetitions;
      collect(await ask({type: 'frame', ...frame}, [frame.bitmap]));
    }
    collect(await ask({type: 'finish'}));
    return {
      model: manifest.model,
      checkpoint: manifest.checkpoint_sha256,
      classes: manifest.classes,
      duration,
      classifiedWindows: samples.length,
      samples,
      poses,
      events: detectEvents(samples, duration, manifest.classes, detectOptions),
    };
  } finally {
    worker.terminate();
    running--;
    signal.removeEventListener('abort', abort);
    video.removeAttribute('src');
    video.load();
    // Load the next worker in the background so a rerun or new video starts tracking at once.
    prepareRuntime(options.assetBase);
  }
}
