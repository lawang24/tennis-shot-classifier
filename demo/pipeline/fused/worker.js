import {loadRuntime, infer, disposeOutputs} from './runtime.js';
import {GRID_FRAMES, gridInput, nearPlayer, trackBallGroup, WIDTH, HEIGHT} from './vision.js';
import {trackRacket} from './racket.js';
import {fillRacketGap} from './flow.js';
import {fps, frames, packWindow, reflectPlayingHand} from './window.js';

let runtime,
  loading,
  mirror,
  leftHanded,
  canvas,
  ctx,
  previousCenter,
  outputIndex = 0;
// GridTrackNet groups tile the native frames from index 0. Samples wait for their group.
const group = {planes: [], samples: []},
  pending = [],
  window = [];

async function emit(row, results) {
  row.gray.delete();
  const observation = {joints: row.joints, ball: row.ball, racket: row.racket};
  for (let i = 0; i < row.repetitions; i++, outputIndex++) {
    window.push(observation);
    if (window.length > frames) window.shift();
    let prediction = null;
    if (window.length === frames) {
      const input = packWindow(window);
      if (input) {
        if (leftHanded) reflectPlayingHand(input);
        const out = await infer(runtime, 'classifier', input, [1, frames, 75]);
        try {
          prediction = {time: (outputIndex + 1 - frames / 2) / fps, scores: Array.from(out.output.data)};
        } finally {
          disposeOutputs(out);
        }
      }
    }
    results.push({time: outputIndex / fps, ...observation, prediction});
  }
}

async function step({bitmap, repetitions, index}) {
  const {cv} = runtime;
  canvas ??= new OffscreenCanvas(bitmap.width, bitmap.height);
  ctx ??= canvas.getContext('2d', {willReadFrequently: true});
  ctx.setTransform(mirror ? -1 : 1, 0, 0, 1, mirror ? canvas.width : 0, 0);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const native = cv.matFromImageData(ctx.getImageData(0, 0, canvas.width, canvas.height));
  const frame = new cv.Mat();
  try {
    cv.resize(native, frame, new cv.Size(WIDTH, HEIGHT), 0, 0, cv.INTER_LINEAR);
    if (index % GRID_FRAMES === 0) {
      if (group.planes.length) throw Error('Native frames arrived out of order');
      group.start = index;
    } else if (index !== group.start + group.planes.length) throw Error('Native frames arrived out of order');
    group.planes.push(gridInput(cv, frame));
    if (repetitions) group.samples.push({frame: frame.clone(), repetitions, offset: index - group.start});
  } finally {
    native.delete();
    frame.delete();
  }
  const results = [];
  if (group.planes.length === GRID_FRAMES) await trackGroup(results);
  return results;
}

// Past the end of the video the last group repeats its final frame.
async function trackGroup(results) {
  const {planes, samples} = group;
  if (!planes.length) return;
  group.planes = [];
  group.samples = [];
  try {
    while (planes.length < GRID_FRAMES) planes.push(planes.at(-1));
    const balls = await trackBallGroup(runtime, planes);
    for (const sample of samples) await track(sample, balls[sample.offset], results);
  } finally {
    for (const sample of samples) sample.frame.delete();
  }
}

async function track({frame, repetitions}, ball, results) {
  const {cv} = runtime;
  const pose = await nearPlayer(runtime, frame, previousCenter);
  previousCenter = pose?.center;
  const racket = await trackRacket(runtime, frame, pose);
  const small = new cv.Mat(),
    gray = new cv.Mat();
  try {
    cv.resize(frame, small, new cv.Size(960, 540), 0, 0, cv.INTER_LINEAR);
    cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
  } finally {
    small.delete();
  }
  pending.push({joints: pose?.joints ?? null, ball, racket, gray, repetitions});
  fillRacketGap(cv, pending);
  if (pending.length === 10) await emit(pending.shift(), results);
}

// The page sends 'load' before a video is chosen so the trackers are ready for the first frame.
function load(base) {
  loading ??= loadRuntime(base);
  return loading;
}

self.onmessage = async ({data}) => {
  if (data.type === 'load') {
    // Errors are reported to the run that sends 'init'.
    load(data.base).catch(() => {});
    return;
  }
  try {
    let results = [];
    if (data.type === 'init') {
      runtime = await load(data.base);
      mirror = data.mirrored;
      leftHanded = data.leftHanded;
    } else if (data.type === 'frame') {
      try {
        results = await step(data);
      } finally {
        data.bitmap.close();
      }
    } else if (data.type === 'finish') {
      await trackGroup(results);
      while (pending.length) await emit(pending.shift(), results);
    } else throw Error('Unknown stroke analysis request');
    self.postMessage({results});
  } catch (error) {
    self.postMessage({error: String(error?.message || error)});
  }
};
