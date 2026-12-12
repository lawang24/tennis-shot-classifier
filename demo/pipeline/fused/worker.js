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
// gridInput writes each native frame's planes into the shared ball input in place.
const group = {count: 0, samples: []},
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
  let native = cv.matFromImageData(ctx.getImageData(0, 0, canvas.width, canvas.height)),
    frame = null;
  try {
    // A same-size resize is a plain copy, so a 1920x1080 source is used as is.
    if (native.cols === WIDTH && native.rows === HEIGHT) {
      frame = native;
      native = null;
    } else {
      frame = new cv.Mat();
      cv.resize(native, frame, new cv.Size(WIDTH, HEIGHT), 0, 0, cv.INTER_LINEAR);
    }
    if (index % GRID_FRAMES === 0) {
      if (group.count) throw Error('Native frames arrived out of order');
      group.start = index;
    } else if (index !== group.start + group.count) throw Error('Native frames arrived out of order');
    gridInput(cv, frame, group.count);
    group.count++;
    if (repetitions) {
      // The sample takes ownership of the frame; trackGroup deletes it.
      group.samples.push({frame, repetitions, offset: index - group.start});
      frame = null;
    }
  } finally {
    native?.delete();
    frame?.delete();
  }
  const results = [];
  if (group.count === GRID_FRAMES) await trackGroup(results);
  return results;
}

// Past the end of the video the last group repeats its final frame.
async function trackGroup(results) {
  const {count, samples} = group;
  if (!count) return;
  group.count = 0;
  group.samples = [];
  try {
    const balls = await trackBallGroup(runtime, count);
    for (const sample of samples) await track(sample, balls[sample.offset], results);
  } finally {
    for (const sample of samples) sample.frame.delete();
  }
}

async function track({frame, repetitions}, ball, results) {
  const {cv} = runtime;
  // Pose and the grayscale image share one 960x540 resize of the frame.
  const small = new cv.Mat();
  let pose, racket, gray;
  try {
    cv.resize(frame, small, new cv.Size(960, 540), 0, 0, cv.INTER_LINEAR);
    pose = await nearPlayer(runtime, frame, previousCenter, small);
    previousCenter = pose?.center;
    racket = await trackRacket(runtime, frame, pose);
    gray = new cv.Mat();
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
