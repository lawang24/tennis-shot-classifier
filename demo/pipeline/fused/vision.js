import {infer, disposeOutputs} from './runtime.js';

export const WIDTH = 1920,
  HEIGHT = 1080;

// OpenCV.js does not garbage collect its C++ allocations.
export function withMats(fn) {
  const owned = [];
  const keep = (mat) => {
    owned.push(mat);
    return mat;
  };
  try {
    return fn(keep);
  } finally {
    for (const mat of owned.reverse()) mat.delete();
  }
}

// x / 255 for every byte, rounded to float32 exactly as the division stored in a Float32Array.
const UNIT = Float32Array.from({length: 256}, (_, i) => i / 255);

export function planar(rgba, bgr = false) {
  const n = rgba.length / 4,
    data = new Float32Array(n * 3);
  const r = bgr ? 2 : 0,
    b = bgr ? 0 : 2;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    data[i] = UNIT[rgba[j + r]];
    data[n + i] = UNIT[rgba[j + 1]];
    data[2 * n + i] = UNIT[rgba[j + b]];
  }
  return data;
}

// scaled, when given, is image already resized to the letterbox's content size with INTER_LINEAR.
export function letterbox(cv, image, size, scaled = null) {
  const gain = size / Math.max(image.cols, image.rows);
  const w = Math.round(image.cols * gain),
    h = Math.round(image.rows * gain);
  const dw = (size - w) % 32,
    dh = (size - h) % 32;
  const left = Math.floor(dw / 2),
    top = Math.floor(dh / 2);
  const data = withMats((keep) => {
    const padded = keep(new cv.Mat());
    let content = scaled;
    if (content?.cols !== w || content?.rows !== h) {
      content = keep(new cv.Mat());
      cv.resize(image, content, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
    }
    cv.copyMakeBorder(
      content,
      padded,
      top,
      dh - top,
      left,
      dw - left,
      cv.BORDER_CONSTANT,
      new cv.Scalar(114, 114, 114, 255),
    );
    return planar(padded.data);
  });
  return {data, shape: [1, 3, h + dh, w + dw], gain, left, top};
}

// pose-strip.onnx is the same pose weights exported for a 544x480 input. With a previous
// center, pose runs on a 480-pixel-wide strip of the 960x540 resize the full letterbox uses,
// padded by 2 rows above and below like the letterbox. The first frame, and any frame where
// the strip finds no near player, use the full frame.
const STRIP = 480;

// scaled is the 960x540 INTER_LINEAR resize of the 1920x1080 frame.
function stripInput(cv, scaled, previous) {
  const x0 = Math.min(960 - STRIP, Math.max(0, Math.floor(previous[0] / 2 + 0.5) - STRIP / 2));
  const data = withMats((keep) => {
    const padded = keep(new cv.Mat());
    const strip = keep(scaled.roi(new cv.Rect(x0, 0, STRIP, 540)));
    cv.copyMakeBorder(strip, padded, 2, 2, 0, 0, cv.BORDER_CONSTANT, new cv.Scalar(114, 114, 114, 255));
    return planar(padded.data);
  });
  return {data, shape: [1, 3, 544, STRIP], gain: 0.5, left: -x0, top: 2};
}

// scaled is the 960x540 INTER_LINEAR resize of frame, shared with the grayscale image.
export async function nearPlayer(runtime, frame, previous, scaled) {
  if (previous) {
    const pose = await decodeNearPlayer(runtime, 'pose-strip', stripInput(runtime.cv, scaled, previous), previous);
    if (pose) return pose;
  }
  return decodeNearPlayer(runtime, 'pose', letterbox(runtime.cv, frame, 960, scaled), previous);
}

async function decodeNearPlayer(runtime, model, {data, shape, gain, left, top}, previous) {
  const out = await infer(runtime, model, data, shape);
  try {
    const tensor = out.output0;
    let best = null,
      bestPriority = -Infinity,
      candidates = 0;
    const toX = (value) => Math.min(WIDTH, Math.max(0, (value - left) / gain));
    const toY = (value) => Math.min(HEIGHT, Math.max(0, (value - top) / gain));
    for (let i = 0; i < tensor.dims[1] && candidates < 12; i++) {
      const row = tensor.data.subarray(i * 57, (i + 1) * 57);
      if (row[4] < 0.25) continue;
      candidates++;
      const box = [toX(row[0]), toY(row[1]), toX(row[2]), toY(row[3])];
      const height = box[3] - box[1];
      if (box[3] < HEIGHT * 0.57 || height < HEIGHT * 0.085) continue;
      const center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
      let priority = box[3] + 0.45 * height + 40 * row[4];
      if (previous) priority -= Math.min(250, Math.hypot(center[0] - previous[0], center[1] - previous[1]));
      if (priority <= bestPriority) continue;
      const joints = row.slice(6);
      for (let j = 0; j < 17; j++) {
        joints[3 * j] = toX(joints[3 * j]);
        joints[3 * j + 1] = toY(joints[3 * j + 1]);
      }
      best = {center, box, joints};
      bestPriority = priority;
    }
    return best;
  } finally {
    disposeOutputs(out);
  }
}

export const GRID_FRAMES = 5;
const GRID_W = 768,
  GRID_H = 432;

// GridTrackNet reads chronological BGR planes of five consecutive native frames.
const gridPlane = 3 * GRID_W * GRID_H,
  gridBuffer = new Float32Array(GRID_FRAMES * gridPlane);

// Returns the BGR planes of one native frame. The frame reader worker computes them and the
// tracker copies them into the shared ball input with setGridSlot.
export function gridInput(cv, frame) {
  return withMats((keep) => {
    const small = keep(new cv.Mat());
    cv.resize(frame, small, new cv.Size(GRID_W, GRID_H), 0, 0, cv.INTER_LINEAR);
    return planar(small.data, true);
  });
}

// Places the slot-th frame's planes of the current group into the shared ball input.
export function setGridSlot(planes, slot) {
  gridBuffer.set(planes, slot * gridPlane);
}

// One position per frame: the first highest-confidence cell at or above 0.5, scaled to 1920x1080.
// A short final group repeats its last frame's planes.
export async function trackBallGroup(runtime, count) {
  for (let slot = count; slot < GRID_FRAMES; slot++)
    gridBuffer.copyWithin(slot * gridPlane, (count - 1) * gridPlane, count * gridPlane);
  const input = gridBuffer;
  const output = await infer(runtime, 'grid', input, [1, 3 * GRID_FRAMES, GRID_H, GRID_W]);
  try {
    const data = output.grid.data,
      [, , rows, cols] = output.grid.dims,
      cells = rows * cols;
    const balls = [];
    for (let f = 0; f < GRID_FRAMES; f++) {
      const base = 3 * f * cells;
      let best = 0;
      for (let i = 1; i < cells; i++) if (data[base + i] > data[base + best]) best = i;
      if (data[base + best] < 0.5) {
        balls.push(null);
        continue;
      }
      const y = Math.floor(best / cols),
        x = best % cols;
      const px = Math.floor((x + data[base + cells + best]) * 16),
        py = Math.floor((y + data[base + 2 * cells + best]) * 16);
      balls.push([Math.floor((px * WIDTH) / GRID_W), Math.floor((py * HEIGHT) / GRID_H)]);
    }
    return balls;
  } finally {
    disposeOutputs(output);
  }
}
