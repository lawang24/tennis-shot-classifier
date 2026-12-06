import {loadRuntime, infer, disposeOutputs} from './runtime.js';
import {ballInput, nearPlayer, trackBall, WIDTH, HEIGHT} from './vision.js';
import {trackRacket} from './racket.js';
import {fillRacketGap} from './flow.js';
import {fps, frames, packWindow, reflectPlayingHand} from './window.js';

let runtime,
  mirror,
  leftHanded,
  canvas,
  ctx,
  previousCenter,
  previousBall,
  lastTracked = -1,
  outputIndex = 0;
const ballHistory = [],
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
    ballHistory.push(ballInput(cv, frame));
    if (ballHistory.length > 3) ballHistory.shift();
    if (!repetitions) return [];
    const pose = await nearPlayer(runtime, frame, previousCenter);
    previousCenter = pose?.center;
    const ball = await trackBall(runtime, ballHistory, index === lastTracked + 1 ? previousBall : null);
    previousBall = ball;
    lastTracked = index;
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
    const results = [];
    if (pending.length === 10) await emit(pending.shift(), results);
    return results;
  } finally {
    native.delete();
    frame.delete();
  }
}

self.onmessage = async ({data}) => {
  try {
    let results = [];
    if (data.type === 'init') {
      runtime = await loadRuntime(data.base);
      mirror = data.mirrored;
      leftHanded = data.leftHanded;
    } else if (data.type === 'frame') {
      try {
        results = await step(data);
      } finally {
        data.bitmap.close();
      }
    } else if (data.type === 'finish') {
      while (pending.length) await emit(pending.shift(), results);
    } else throw Error('Unknown stroke analysis request');
    self.postMessage({results});
  } catch (error) {
    self.postMessage({error: String(error?.message || error)});
  }
};
