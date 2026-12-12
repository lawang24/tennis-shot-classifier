import {loadOpenCV, loadRuntime, infer, disposeOutputs} from './runtime.js';
import {GRID_FRAMES, gridInput, nearPlayer, setGridSlot, trackBallGroup, WIDTH, HEIGHT} from './vision.js';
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
// setGridSlot copies each native frame's planes into the shared ball input.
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

// The frame reader worker converts each decoded frame while this worker waits for its models.
// It returns the GridTrackNet planes and, for sampled frames, the 1920x1080 RGBA frame, its
// 960x540 INTER_LINEAR resize (shared by pose and the grayscale image) and that grayscale image.
function read(cv, {bitmap, repetitions, index, mirrored}) {
  canvas ??= new OffscreenCanvas(bitmap.width, bitmap.height);
  ctx ??= canvas.getContext('2d', {willReadFrequently: true});
  ctx.setTransform(mirrored ? -1 : 1, 0, 0, 1, mirrored ? canvas.width : 0, 0);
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
    const packet = {index, repetitions, plane: gridInput(cv, frame), rgba: null, small: null, gray: null};
    if (repetitions) {
      packet.rgba = frame.data.slice();
      const small = new cv.Mat(),
        gray = new cv.Mat();
      try {
        cv.resize(frame, small, new cv.Size(960, 540), 0, 0, cv.INTER_LINEAR);
        cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
        packet.small = small.data.slice();
        packet.gray = gray.data.slice();
      } finally {
        small.delete();
        gray.delete();
      }
    }
    return packet;
  } finally {
    native?.delete();
    frame?.delete();
  }
}

function matFrom(cv, rows, cols, type, bytes) {
  const mat = new cv.Mat(rows, cols, type);
  mat.data.set(bytes);
  return mat;
}

async function step({plane, rgba, small, gray, repetitions, index}) {
  const {cv} = runtime;
  if (index % GRID_FRAMES === 0) {
    if (group.count) throw Error('Native frames arrived out of order');
    group.start = index;
  } else if (index !== group.start + group.count) throw Error('Native frames arrived out of order');
  setGridSlot(plane, group.count);
  group.count++;
  if (repetitions) {
    // The sample owns these images; trackGroup deletes them.
    const sample = {frame: null, small: null, gray: null, repetitions, offset: index - group.start};
    try {
      sample.frame = matFrom(cv, HEIGHT, WIDTH, cv.CV_8UC4, rgba);
      sample.small = matFrom(cv, 540, 960, cv.CV_8UC4, small);
      sample.gray = matFrom(cv, 540, 960, cv.CV_8UC1, gray);
    } catch (error) {
      deleteSample(sample);
      throw error;
    }
    group.samples.push(sample);
  }
  const results = [];
  if (group.count === GRID_FRAMES) await trackGroup(results);
  return results;
}

function deleteSample(sample) {
  sample.frame?.delete();
  sample.small?.delete();
  sample.gray?.delete();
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
    for (const sample of samples) deleteSample(sample);
  }
}

async function track(sample, ball, results) {
  const {cv} = runtime;
  const {frame, small, gray, repetitions} = sample;
  const pose = await nearPlayer(runtime, frame, previousCenter, small);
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
    if (packet.rgba) transfer.push(packet.rgba.buffer, packet.small.buffer, packet.gray.buffer);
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
