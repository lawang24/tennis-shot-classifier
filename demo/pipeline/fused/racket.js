import {infer, disposeOutputs} from './runtime.js';
import {WIDTH, HEIGHT, letterbox, withMats} from './vision.js';

// Recover the racket head from the broad part of the segmentation mask.
// The thinner shaft is excluded before fitting the ellipse, as in training.
function headEllipse(cv, mask, ox, oy) {
  return withMats((keep) => {
    const dt = keep(new cv.Mat()),
      core = keep(new cv.Mat()),
      binary = keep(new cv.Mat());
    cv.distanceTransform(mask, dt, cv.DIST_L2, 5);
    const max = cv.minMaxLoc(dt).maxVal;
    if (max < 2) return null;
    let mass = 0,
      sx = 0,
      sy = 0;
    const distanceData = dt.data32F;
    for (let i = 0; i < distanceData.length; i++) {
      const weight = distanceData[i] ** 3;
      mass += weight;
      sx += weight * (i % mask.cols);
      sy += weight * Math.floor(i / mask.cols);
    }
    const cx = sx / mass,
      cy = sy / mass;
    cv.threshold(dt, core, 0.35 * max, 255, cv.THRESH_BINARY);
    core.convertTo(binary, cv.CV_8U);
    const labels = keep(new cv.Mat()),
      stats = keep(new cv.Mat()),
      centroids = keep(new cv.Mat());
    const count = cv.connectedComponentsWithStats(binary, labels, stats, centroids, 8, cv.CV_32S);
    if (count < 2) return null;
    let largest = 1;
    for (let i = 2; i < count; i++) if (stats.intAt(i, 4) > stats.intAt(largest, 4)) largest = i;
    let xx = 0,
      xy = 0,
      yy = 0;
    const positions = [];
    const labelData = labels.data32S;
    for (let i = 0; i < labelData.length; i++)
      if (labelData[i] === largest) {
        positions.push(i);
        const x = (i % mask.cols) - centroids.doubleAt(largest, 0),
          y = Math.floor(i / mask.cols) - centroids.doubleAt(largest, 1);
        xx += x * x;
        xy += x * y;
        yy += y * y;
      }
    const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
    const axial = (x, y) => Math.abs((x - cx) * Math.cos(angle) + (y - cy) * Math.sin(angle));
    const distances = positions
      .map((i) => axial(i % mask.cols, Math.floor(i / mask.cols)))
      .sort((a, b) => a - b);
    const q = 0.98 * (distances.length - 1),
      fraction = q - Math.floor(q);
    const extent = distances[Math.floor(q)] * (1 - fraction) + distances[Math.ceil(q)] * fraction;
    const half = Math.max(extent + max * 0.7, max * 1.3);
    const contours = keep(new cv.MatVector()),
      hierarchy = keep(new cv.Mat());
    cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE);
    let outline = null,
      area = 0;
    for (let i = 0; i < contours.size(); i++) {
      const contour = keep(contours.get(i)),
        a = cv.contourArea(contour);
      if (a > area) {
        outline = contour;
        area = a;
      }
    }
    if (!outline) return null;
    const points = [];
    for (let i = 0; i < outline.data32S.length; i += 2) {
      const x = outline.data32S[i],
        y = outline.data32S[i + 1];
      if (axial(x, y) < half) points.push(x, y);
    }
    if (points.length < 20) return null;
    const ellipse = cv.fitEllipse(keep(cv.matFromArray(points.length / 2, 1, cv.CV_32FC2, points)));
    const {width: w, height: h} = ellipse.size,
      major = Math.max(w, h),
      minor = Math.min(w, h);
    if (!Number.isFinite(ellipse.center.x + ellipse.center.y + major + minor) || minor < 5 || major > 500)
      return null;
    const useFit = Math.hypot(ellipse.center.x - cx, ellipse.center.y - cy) < 0.25 * major;
    return {
      xy: [ox + (useFit ? ellipse.center.x : cx), oy + (useFit ? ellipse.center.y : cy)],
      major,
      minor,
      angle: ellipse.angle + (w < h ? 90 : 0),
      flow: false,
    };
  });
}

function racketMask(cv, proto, coefficients, box, input, crop) {
  const [, channels, h, w] = proto.dims,
    nw = input.shape[3],
    nh = input.shape[2];
  return withMats((keep) => {
    const logits = keep(cv.Mat.zeros(h, w, cv.CV_32F));
    const x0 = Math.max(0, Math.ceil((box[0] * w) / nw)),
      x1 = Math.min(w, Math.ceil((box[2] * w) / nw));
    const y0 = Math.max(0, Math.ceil((box[1] * h) / nh)),
      y1 = Math.min(h, Math.ceil((box[3] * h) / nh));
    const values = logits.data32F,
      planes = proto.data;
    for (let c = 0; c < channels; c++) {
      for (let y = y0; y < y1; y++)
        for (let x = x0; x < x1; x++) {
          const i = y * w + x;
          values[i] += coefficients[c] * planes[c * w * h + i];
        }
    }
    const up = keep(new cv.Mat()),
      binary = keep(new cv.Mat());
    cv.resize(logits, up, new cv.Size(nw, nh), 0, 0, cv.INTER_LINEAR);
    cv.threshold(up, up, 0, 255, cv.THRESH_BINARY);
    up.convertTo(binary, cv.CV_8U);
    const contours = keep(new cv.MatVector()),
      hier = keep(new cv.Mat());
    cv.findContours(binary, contours, hier, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    if (!contours.size()) return null;
    const pts = keep(new cv.MatVector());
    const low = [WIDTH, HEIGHT],
      high = [0, 0],
      polygons = [];
    for (let i = 0; i < contours.size(); i++) {
      const p = keep(contours.get(i)),
        coords = [];
      for (let j = 0; j < p.data32S.length; j += 2) {
        const x = Math.max(0, Math.min(crop.width, (p.data32S[j] - input.left) / input.gain)) + crop.x;
        const y = Math.max(0, Math.min(crop.height, (p.data32S[j + 1] - input.top) / input.gain)) + crop.y;
        low[0] = Math.min(low[0], x);
        low[1] = Math.min(low[1], y);
        high[0] = Math.max(high[0], x);
        high[1] = Math.max(high[1], y);
        coords.push(x, y);
      }
      polygons.push(coords);
    }
    const ox = Math.max(0, Math.floor(low[0] - 2)),
      oy = Math.max(0, Math.floor(low[1] - 2));
    const mw = Math.min(WIDTH, Math.ceil(high[0] + 3)) - ox,
      mh = Math.min(HEIGHT, Math.ceil(high[1] + 3)) - oy;
    if (mw < 2 || mh < 2) return null;
    const mask = keep(cv.Mat.zeros(mh, mw, cv.CV_8U));
    for (const polygon of polygons) {
      const coords = polygon.map((v, i) => Math.round(v - (i % 2 ? oy : ox)));
      pts.push_back(keep(cv.matFromArray(coords.length / 2, 1, cv.CV_32SC2, coords)));
    }
    cv.fillPoly(mask, pts, new cv.Scalar(255));
    return headEllipse(cv, mask, ox, oy);
  });
}

export async function trackRacket(runtime, frame, pose) {
  if (!pose) return null;
  const wrists = [9, 10].filter((i) => pose.joints[3 * i + 2] >= 0.3);
  if (!wrists.length) return null;
  const [x0, y0, x1, y1] = pose.box,
    height = y1 - y0,
    pad = height * 0.65;
  const x = Math.max(0, Math.floor(x0 - pad)),
    y = Math.max(0, Math.floor(y0 - pad));
  const crop = new runtime.cv.Rect(
    x,
    y,
    Math.min(WIDTH, Math.ceil(x1 + pad)) - x,
    Math.min(HEIGHT, Math.ceil(y1 + pad)) - y,
  );
  const input = withMats((keep) => letterbox(runtime.cv, keep(frame.roi(crop)), 640));
  const out = await infer(runtime, 'racket', input.data, input.shape);
  try {
    const boxes = out.output0;
    let best = null,
      bestScore = -Infinity;
    for (let i = 0; i < boxes.dims[1]; i++) {
      const row = boxes.data.subarray(i * 38, (i + 1) * 38);
      if (row[4] < 0.2 || row[5] !== 38) continue;
      const head = racketMask(runtime.cv, out.output1, row.subarray(6), row, input, crop);
      if (!head) continue;
      const dist = Math.min(
        ...wrists.map((j) =>
          Math.hypot(pose.joints[3 * j] - head.xy[0], pose.joints[3 * j + 1] - head.xy[1]),
        ),
      );
      if (
        head.major < Math.max(10, height * 0.08) ||
        head.major > Math.max(65, height * 0.42) ||
        dist > height * 0.65 ||
        (head.minor / head.major < 0.2 && dist < height * 0.13)
      )
        continue;
      const score = row[4] - (dist / height) * 0.2;
      if (score > bestScore) {
        best = head;
        bestScore = score;
      }
    }
    return best;
  } finally {
    disposeOutputs(out);
  }
}
