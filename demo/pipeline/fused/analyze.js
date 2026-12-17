import manifest from '../../../tennis_shot_classifier/assets/manifest.json' with {type: 'json'};
import {detectEvents} from '../../events/events.js';
import {waitForMedia} from '../media.js';
import {nativeFrames, sourceDuration, VideoReadError} from './source.js';
import {detectOptions} from './config.js';

// One spare pair of workers loads OpenCV and the ONNX sessions before a video is chosen.
// Each pair runs a single analysis, so every run starts from fresh tracker state.
// The tracker worker runs the models; the reader worker converts decoded frames meanwhile.
let spare,
  running = 0;
// Frames read ahead of the tracker. More than one GridTrackNet group (5 frames), so the next
// group is ready when the tracker finishes the current one.
const READ_AHEAD = 8;

// The runtime folder holds worker.js, OpenCV.js, ONNX Runtime Web and the models. The demo
// stages it under its asset base; library callers pass runtimeUrl, the folder itself.
function runtimeBase({assetBase, runtimeUrl}) {
  if (runtimeUrl) return new URL(String(runtimeUrl).replace(/\/?$/, '/'), location.href).href;
  return new URL('runtime/stroke-gru/', new URL(assetBase, location.href)).href;
}

export function prepareRuntime(where) {
  if (spare || running) return;
  const base = runtimeBase(where);
  const worker = new Worker(base + 'worker.js'),
    reader = new Worker(base + 'worker.js');
  const prepared = {base, worker, reader, failed: false};
  // A script error fires before a run attaches its handlers, so start that run on new workers.
  for (const w of [worker, reader]) w.addEventListener('error', () => { prepared.failed = true; }, {once: true});
  worker.postMessage({type: 'load', base});
  reader.postMessage({type: 'load-reader', base});
  spare = prepared;
}

// Stops the spare workers that prepareRuntime loaded, freeing their models.
export function releaseRuntime() {
  spare?.worker.terminate();
  spare?.reader.terminate();
  spare = undefined;
}

function takeWorkers(base) {
  const prepared = spare;
  spare = undefined;
  if (prepared?.base === base && !prepared.failed) return prepared;
  prepared?.worker.terminate();
  prepared?.reader.terminate();
  return {worker: new Worker(base + 'worker.js'), reader: new Worker(base + 'worker.js')};
}

// Requests to the reader worker carry ids, so several frames can be in flight.
// The reader uses addEventListener and leaves onmessage to the tracker protocol.
function frameReader(reader, base, mirrored) {
  const waiting = new Map();
  let next = 0;
  const fail = (error) => {
    for (const {reject} of waiting.values()) reject(error);
    waiting.clear();
  };
  reader.addEventListener('message', ({data}) => {
    const request = waiting.get(data.id);
    if (!request) return;
    waiting.delete(data.id);
    if (data.error) request.reject(new Error(data.error));
    else request.resolve(data.packet);
  });
  reader.addEventListener('error', (e) => fail(new Error(e.message || 'Could not load the frame reader runtime.')));
  return {
    read({bitmap, repetitions, index}) {
      const id = next++;
      const packet = new Promise((resolve, reject) => waiting.set(id, {resolve, reject}));
      // The error surfaces when the frame is awaited; until then it must not be reported as unhandled.
      packet.catch(() => {});
      reader.postMessage({type: 'read', id, base, mirrored, bitmap, repetitions, index}, [bitmap]);
      return packet;
    },
    fail,
  };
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
  const base = runtimeBase(options);
  const {worker, reader} = takeWorkers(base);
  const frames = frameReader(reader, base, options.mirrored);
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
    reader.terminate();
    const canceled = new DOMException('Canceled', 'AbortError');
    frames.fail(canceled);
    rejectPending?.(canceled);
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
    // Frames are tracked in order; the reader stays up to READ_AHEAD frames ahead.
    const queue = [];
    const trackNext = async () => {
      const packet = await queue.shift();
      const transfer = [packet.plane.buffer];
      if (packet.rgba) transfer.push(packet.rgba.buffer, packet.small.buffer, packet.gray.buffer);
      collect(await ask({type: 'frame', ...packet}, transfer));
    };
    let emitted = 0;
    for await (const frame of nativeFrames(options.blob, video, duration, signal, useWebCodecs)) {
      signal.throwIfAborted();
      // Copy the frame for the on-page preview before the bitmap is transferred to the reader.
      if (frame.repetitions > 0) options.preview?.(frame.bitmap, emitted / 30);
      emitted += frame.repetitions;
      queue.push(frames.read(frame));
      if (queue.length > READ_AHEAD) await trackNext();
    }
    while (queue.length) await trackNext();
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
    reader.terminate();
    frames.fail(new DOMException('The analysis ended', 'AbortError'));
    running--;
    signal.removeEventListener('abort', abort);
    video.removeAttribute('src');
    video.load();
    // Load the next worker in the background so a rerun or new video starts tracking at once.
    if (options.prepareNext !== false) prepareRuntime(options);
  }
}
