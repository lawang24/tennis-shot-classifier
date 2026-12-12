import {loadOpenCV, loadRuntime, infer, disposeOutputs} from './runtime.js';
import {GRID_FRAMES, gridInput, nearPlayer, trackBallGroup, WIDTH, HEIGHT} from './vision.js';
import {trackRacket} from './racket.js';
import {fillRacketGap} from './flow.js';
import {fps, frames, packWindow, reflectPlayingHand} from './window.js';

let runtime,
  loading,
  reader,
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

// The frame reader worker converts each decoded frame while this worker waits for its models.
// It returns the 1920x1080 RGBA frame, the GridTrackNet planes and the 960x540 grayscale image.
function read(cv, {bitmap, repetitions, index, mirrored}) {
  canvas ??= new OffscreenCanvas(bitmap.width, bitmap.height);
  ctx ??= canvas.getContext('2d', {willReadFrequently: true});
  ctx.setTransform(mirrored ? -1 : 1, 0, 0, 1, mirrored ? canvas.width : 0, 0);
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  const native = cv.matFromImageData(ctx.getImageData(0, 0, canvas.width, canvas.height));
  const frame = new cv.Mat();
  try {
    cv.resize(native, frame, new cv.Size(WIDTH, HEIGHT), 0, 0, cv.INTER_LINEAR);
    const packet = {index, repetitions, plane: gridInput(cv, frame), rgba: null, gray: null};
    if (repetitions) {
      packet.rgba = frame.data.slice();
      const small = new cv.Mat(),
        gray = new cv.Mat();
      try {
        cv.resize(frame, small, new cv.Size(960, 540), 0, 0, cv.INTER_LINEAR);
        cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
        packet.gray = gray.data.slice();
      } finally {
        small.delete();
        gray.delete();
      }
    }
    return packet;
  } finally {
    native.delete();
    frame.delete();
  }
}

function matFrom(cv, rows, cols, type, bytes) {
  const mat = new cv.Mat(rows, cols, type);
  mat.data.set(bytes);
  return mat;
}

async function step({plane, rgba, gray, repetitions, index}) {
  const {cv} = runtime;
  if (index % GRID_FRAMES === 0) {
    if (group.planes.length) throw Error('Native frames arrived out of order');
    group.start = index;
  } else if (index !== group.start + group.planes.length) throw Error('Native frames arrived out of order');
  group.planes.push(plane);
  if (repetitions) {
    const frame = matFrom(cv, HEIGHT, WIDTH, cv.CV_8UC4, rgba);
    try {
      group.samples.push({frame, gray: matFrom(cv, 540, 960, cv.CV_8UC1, gray), repetitions, offset: index - group.start});
    } catch (error) {
      frame.delete();
      throw error;
    }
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
    for (const sample of samples) {
      sample.frame.delete();
      sample.gray?.delete();
    }
  }
}

async function track(sample, ball, results) {
  const {cv} = runtime;
  const {frame, gray, repetitions} = sample;
  const pose = await nearPlayer(runtime, frame, previousCenter);
  previousCenter = pose?.center;
  const racket = await trackRacket(runtime, frame, pose);
  // The pending row owns the grayscale image from here on.
  sample.gray = null;
  pending.push({joints: pose?.joints ?? null, ball, racket, gray, repetitions});
  fillRacketGap(cv, pending);
  if (pending.length === 10) await emit(pending.shift(), results);
}

// The page sends 'load' before a video is chosen so the trackers are ready for the first frame.
function load(base) {
  loading ??= loadRuntime(base);
  return loading;
}

// A frame reader worker answers each 'read' with its id; requests are handled in order.
function loadReader(base) {
  reader ??= loadOpenCV(base);
  return reader;
}

async function readFrame(data) {
  try {
    const {cv} = await loadReader(data.base);
    const packet = read(cv, data);
    const transfer = [packet.plane.buffer];
    if (packet.rgba) transfer.push(packet.rgba.buffer, packet.gray.buffer);
    self.postMessage({id: data.id, packet}, transfer);
  } catch (error) {
    self.postMessage({id: data.id, error: String(error?.message || error)});
  } finally {
    data.bitmap.close();
  }
}

self.onmessage = async ({data}) => {
  if (data.type === 'read') return readFrame(data);
  if (data.type === 'load-reader') {
    loadReader(data.base).catch(() => {});
    return;
  }
  if (data.type === 'load') {
    // Errors are reported to the run that sends 'init'.
    load(data.base).catch(() => {});
    return;
  }
  try {
    let results = [];
    if (data.type === 'init') {
      runtime = await load(data.base);
      leftHanded = data.leftHanded;
    } else if (data.type === 'frame') {
      results = await step(data);
    } else if (data.type === 'finish') {
      await trackGroup(results);
      while (pending.length) await emit(pending.shift(), results);
    } else throw Error('Unknown stroke analysis request');
    self.postMessage({results});
  } catch (error) {
    self.postMessage({error: String(error?.message || error)});
  }
};
