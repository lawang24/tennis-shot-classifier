import manifest from '../../../tennis_shot_classifier/assets/manifest.json' with {type: 'json'};
import {detectEvents} from '../../../demo/events/events.js';
import {detectOptions} from '../../../demo/pipeline/fused/config.js';
import {analyzeVideo as analyze, prepareRuntime, releaseRuntime as release} from '../../../demo/pipeline/fused/analyze.js';

/** The released model: its name, checkpoint, class order and default stroke settings. */
export const model = Object.freeze({
  name: manifest.model,
  checkpoint: manifest.checkpoint_sha256,
  classes: Object.freeze([...manifest.classes]),
  threshold: detectOptions.threshold,
  minGap: detectOptions.minGap,
});

function requireRuntimeUrl(runtimeUrl) {
  if (!runtimeUrl) {
    throw new TypeError('Pass runtimeUrl: the folder where `npx tennis-shot-classifier install-runtime` put the runtime.');
  }
  if (typeof document === 'undefined' || typeof Worker === 'undefined') {
    throw new Error('tennis-shot-classifier runs in a browser page; it needs DOM video and Web Workers.');
  }
  return runtimeUrl;
}

/** Starts loading the trackers and model in background workers, so the next analysis starts at once. */
export function preloadRuntime({runtimeUrl} = {}) {
  prepareRuntime({runtimeUrl: requireRuntimeUrl(runtimeUrl)});
}

/** Stops preloaded workers and frees the memory their models use. */
export function releaseRuntime() {
  release();
}

/** Turns window scores into strokes. Use it to re-detect with other settings without re-analyzing. */
export function detectStrokes(samples, duration, {threshold = model.threshold, minGap = model.minGap} = {}) {
  return detectEvents(samples, duration, manifest.classes, {...detectOptions, threshold, minGap});
}

/** Analyzes a video file and resolves with the strokes, every window's scores and the tracked poses. */
export async function analyzeVideo(video, options = {}) {
  const {runtimeUrl, leftHanded = false, mirrored = false, signal, onProgress, onFrame, keepWarm = false} = options;
  requireRuntimeUrl(runtimeUrl);
  if (!(video instanceof Blob)) throw new TypeError('analyzeVideo expects a File or Blob.');
  const abort = new AbortController();
  const forward = () => abort.abort(signal.reason);
  if (signal?.aborted) forward();
  else signal?.addEventListener('abort', forward, {once: true});
  const url = URL.createObjectURL(video);
  try {
    const result = await analyze(url, {
      blob: video,
      runtimeUrl,
      mirrored: !!mirrored,
      leftHanded: !!leftHanded,
      preview: onFrame,
      prepareNext: !!keepWarm,
    }, abort.signal, (message, percent, update) => {
      onProgress?.({message, percent, ...update});
    });
    return {
      ...(typeof video.name === 'string' ? {source: video.name} : {}),
      leftHanded: !!leftHanded,
      mirrored: !!mirrored,
      ...result,
    };
  } finally {
    signal?.removeEventListener('abort', forward);
    URL.revokeObjectURL(url);
  }
}
