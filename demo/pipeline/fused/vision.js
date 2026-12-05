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

export function planar(rgba, bgr = false) {
  const n = rgba.length / 4,
    data = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    data[i] = rgba[i * 4 + (bgr ? 2 : 0)] / 255;
    data[n + i] = rgba[i * 4 + 1] / 255;
    data[2 * n + i] = rgba[i * 4 + (bgr ? 0 : 2)] / 255;
  }
  return data;
}

export function letterbox(cv, image, size) {
  const gain = size / Math.max(image.cols, image.rows);
  const w = Math.round(image.cols * gain),
    h = Math.round(image.rows * gain);
  const dw = (size - w) % 32,
    dh = (size - h) % 32;
  const left = Math.floor(dw / 2),
    top = Math.floor(dh / 2);
  const data = withMats((keep) => {
    const scaled = keep(new cv.Mat()),
      padded = keep(new cv.Mat());
    cv.resize(image, scaled, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);
    cv.copyMakeBorder(
      scaled,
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

export async function nearPlayer(runtime, frame, previous) {
  const {data, shape, gain, left, top} = letterbox(runtime.cv, frame, 960);
  const out = await infer(runtime, 'pose', data, shape);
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

export function ballInput(cv, frame) {
  return withMats((keep) => {
    const small = keep(new cv.Mat());
    cv.resize(frame, small, new cv.Size(640, 360), 0, 0, cv.INTER_LINEAR);
    return planar(small.data, true);
  });
}

export async function trackBall(runtime, history, previous) {
  if (history.length < 3) return null;
  const frames = new Float32Array(9 * 360 * 640);
  history.forEach((values, i) => frames.set(values, (2 - i) * values.length));
  const output = await infer(runtime, 'ball', frames, [1, 9, 360, 640]);
  const {cv} = runtime;
  try {
    return withMats((keep) => {
      const mask = keep(cv.matFromArray(360, 640, cv.CV_8UC1, output.output.data));
      const circles = keep(new cv.Mat());
      cv.HoughCircles(mask, circles, cv.HOUGH_GRADIENT, 1, 1, 50, 2, 2, 7);
      for (let i = 0; i < circles.data32F.length; i += 3) {
        const x = 3 * circles.data32F[i],
          y = 3 * circles.data32F[i + 1];
        if (!previous || Math.hypot(x - previous[0], y - previous[1]) < 180) return [x, y];
      }
      return null;
    });
  } finally {
    disposeOutputs(output);
  }
}
