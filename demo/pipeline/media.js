import {decodeTennisRnnScores, TENNIS_RNN_OPTIONS} from '../events/events.js';
import { createSequentialSource } from './sequential-decoder.js';

const abortError = () => new DOMException('Cancelled', 'AbortError');
export const MODEL_VERSION = 'tennis-rnn-v1';
export const DEFAULT_OPTIONS = Object.freeze({
  handedness: 'right', mirrored: false, ...TENNIS_RNN_OPTIONS,
});

export function waitForMedia(video, event, signal, trigger) {
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer);
      video.removeEventListener(event, done);
      video.removeEventListener('error', failed);
      signal?.removeEventListener('abort', aborted);
    };
    const done = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new Error('This browser cannot decode the video. Try an H.264 MP4 or a WebM file.')); };
    const aborted = () => { cleanup(); reject(abortError()); };
    const timer = setTimeout(() => { cleanup(); reject(new Error('Video decoding timed out. Try a shorter MP4 clip.')); }, 30000);
    video.addEventListener(event, done, { once: true });
    video.addEventListener('error', failed, { once: true });
    signal?.addEventListener('abort', aborted, { once: true });
    if (signal?.aborted) return aborted();
    try { trigger?.(); } catch (error) { cleanup(); reject(error); }
  });
}

export async function analyzeVideo(url, options = {}, signal = new AbortController().signal, progress = () => {}) {
  const {
    blob: suppliedBlob, assetBase = './', onReader, includeSamples = false, includePose = false,
    trace = false, hashInputs = false, ...overrides
  } = options;
  const settings = {...DEFAULT_OPTIONS, ...overrides};
  if (!['right', 'left'].includes(settings.handedness) || typeof settings.mirrored !== 'boolean') {
    throw new Error('Choose valid handedness and mirroring settings.');
  }
  for (const name of ['threshold', 'minGap', 'before', 'after']) {
    if (!Number.isFinite(settings[name]) || settings[name] < 0) throw new Error('Invalid analysis setting: ' + name);
  }
  if (settings.threshold > 1 || settings.after === 0) throw new Error('Invalid analysis settings.');
  const base = new URL(assetBase, location.href).href;
  const diagnostics = {includeSamples, includePose, trace: trace || hashInputs, hashInputs};
  let result, reader;
  try {
    const blob = suppliedBlob || await (await fetch(url, { signal })).blob();
    result = await analyzeAttempt(url, settings, signal, progress, base, diagnostics, blob);
    reader = 'Fast detection';
  } catch (error) {
    if (signal.aborted || error?.name === 'AbortError') throw error;
    progress('Using the compatibility reader for this video…', 0);
    // Each attempt owns a fresh worker, crop and sequence state.
    result = await analyzeAttempt(url, settings, signal, progress, base, diagnostics);
    reader = 'Compatibility reader used for this video';
  }
  onReader?.(reader);
  return {...result, model: MODEL_VERSION, runtime: 'browser', reader, options: settings};
}

async function analyzeAttempt(url, options, signal, progress, base, diagnostics, blob) {
  let source, pending;
  const worker = new Worker(`${base}runtime/tennis-worker.js`);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  const ask = (message, transfer = []) => new Promise((resolve, reject) => {
    const cleanup = () => { clearTimeout(timer); worker.onmessage = null; worker.onerror = null; signal.removeEventListener('abort', aborted); };
    const aborted = () => { cleanup(); reject(abortError()); };
    const timer = setTimeout(() => { cleanup(); reject(new Error('Tennis RNN analysis timed out. Reload the page and try a shorter clip.')); }, 120000);
    worker.onmessage = ({ data }) => { cleanup(); data.type === 'error' ? reject(new Error(data.message)) : resolve(data); };
    worker.onerror = (event) => { cleanup(); reject(new Error(event.message || 'Could not load Tennis RNN. Run npm run setup and reload.')); };
    signal.addEventListener('abort', aborted, { once: true });
    if (signal.aborted) return aborted();
    worker.postMessage(message, transfer);
  });
  const stop = () => worker.terminate();
  signal.addEventListener('abort', stop, { once: true });
  try {
    const samples = [];
    const poses = diagnostics.includePose ? [] : undefined;
    progress('Loading Tennis RNN…', 0, {samples, poses, time: 0, duration: 0});
    await ask({ type: 'init', base, options, diagnostics });
    await waitForMedia(video, 'loadeddata', signal, () => { video.src = url; });
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    const traces = diagnostics.trace ? [] : null;
    const count = Math.ceil(video.duration * 30);
    if (blob) {
      // Preserve the video element's initial frame exactly as in the baseline.
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      source = await createSequentialSource(blob, signal);
    }
    const acquire = async (i) => {
      const time = Math.min(i / 30, video.duration - .001);
      if (source) {
        if (i !== 0) await source.draw(ctx, time, canvas.width, canvas.height);
      } else {
        if (Math.abs(video.currentTime - time) > .001) await waitForMedia(video, 'seeked', signal, () => { video.currentTime = time; });
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      }
      const bitmap = await createImageBitmap(canvas);
      if (signal.aborted) { bitmap.close(); throw abortError(); }
      return { bitmap, time };
    };
    for (let i = 0; i < count; i++) {
      if (signal.aborted) throw abortError();
      const { bitmap, time } = await (pending || acquire(i));
      pending = null;
      if (source && i + 1 < count) {
        pending = acquire(i + 1);
        pending.catch(() => {});
      }
      const { prediction, trace, pose } = await ask({ type: 'frame', bitmap, time }, [bitmap]);
      if (pose) poses.push(pose);
      if (traces) traces.push(trace);
      if (prediction) samples.push(prediction);
      if (i % 5 === 0 || i === count - 1) {
        progress(`Tennis RNN · ${Math.round(time)} of ${Math.round(video.duration)} seconds analyzed`,
          (i + 1) / count * 100, {samples, poses, time, duration: video.duration});
      }
    }
    return {
      events: decodeTennisRnnScores(samples, video.duration, options),
      duration: video.duration,
      width: video.videoWidth,
      height: video.videoHeight,
      frames: count,
      classifiedWindows: samples.length,
      ...(diagnostics.includeSamples || traces ? {samples} : {}),
      ...(poses ? {poses} : {}),
      ...(traces ? {traces} : {}),
    };
  } finally {
    await source?.close();
    if (pending) { try { (await pending).bitmap.close(); } catch {} }
    signal.removeEventListener('abort', stop);
    worker.terminate();
    video.removeAttribute('src');
    video.load();
  }
}
