import {withMats} from './vision.js';

// OpenCV.js exposes pyramidal LK but omits estimateAffinePartial2D. Fit
// the same four-parameter similarity transform to bidirectional inliers.
function fitSimilarity(pairs) {
  let ax = 0,
    ay = 0,
    bx = 0,
    by = 0;
  for (const [x, y, u, v] of pairs) {
    ax += x;
    ay += y;
    bx += u;
    by += v;
  }
  ax /= pairs.length;
  ay /= pairs.length;
  bx /= pairs.length;
  by /= pairs.length;
  let dot = 0,
    cross = 0,
    norm = 0;
  for (const [x, y, u, v] of pairs) {
    dot += (x - ax) * (u - bx) + (y - ay) * (v - by);
    cross += (x - ax) * (v - by) - (y - ay) * (u - bx);
    norm += (x - ax) ** 2 + (y - ay) ** 2;
  }
  if (norm < 1e-6) return null;
  const a = dot / norm,
    b = cross / norm;
  return {a, b, tx: bx - a * ax + b * ay, ty: by - b * ax - a * ay};
}

function robustSimilarity(pairs) {
  let best = [],
    error = Infinity,
    pairIndex = 0,
    nextTrial = 0;
  const total = (pairs.length * (pairs.length - 1)) / 2,
    step = Math.max(1, total / 150);
  for (let i = 0; i < pairs.length; i++)
    for (let j = i + 1; j < pairs.length; j++) {
      if (pairIndex++ < Math.ceil(nextTrial)) continue;
      nextTrial += step;
      const fit = fitSimilarity([pairs[i], pairs[j]]);
      if (!fit) continue;
      const inliers = [];
      let cost = 0;
      for (const p of pairs) {
        const [x, y, u, v] = p;
        const d = (fit.a * x - fit.b * y + fit.tx - u) ** 2 + (fit.b * x + fit.a * y + fit.ty - v) ** 2;
        if (d < 1.7 ** 2) {
          inliers.push(p);
          cost += d;
        }
      }
      if (inliers.length > best.length || (inliers.length === best.length && cost < error)) {
        best = inliers;
        error = cost;
      }
    }
  return best.length >= 5 && best.length >= pairs.length * 0.5 ? fitSimilarity(best) : null;
}

function predict(cv, from, to, head) {
  const a = head.major / 4,
    b = head.minor / 4;
  if (a < 3 || b < 1) return null;
  return withMats((keep) => {
    const mask = keep(cv.Mat.zeros(from.rows, from.cols, cv.CV_8U));
    const [x, y] = head.xy.map((v) => v / 2);
    cv.ellipse(
      mask,
      new cv.Point(Math.round(x), Math.round(y)),
      new cv.Size(Math.max(2, Math.floor(a)), Math.max(2, Math.floor(b))),
      head.angle,
      0,
      360,
      new cv.Scalar(255),
      5,
    );
    const pts = keep(new cv.Mat());
    cv.goodFeaturesToTrack(from, pts, 60, 0.008, 3, mask);
    if (pts.rows < 5) return null;
    const next = keep(new cv.Mat()),
      back = keep(new cv.Mat()),
      st = keep(new cv.Mat()),
      st2 = keep(new cv.Mat());
    const err = keep(new cv.Mat()),
      err2 = keep(new cv.Mat()),
      win = new cv.Size(25, 25);
    cv.calcOpticalFlowPyrLK(from, to, pts, next, st, err, win, 3, new cv.TermCriteria(3, 25, 0.01));
    cv.calcOpticalFlowPyrLK(to, from, next, back, st2, err2, win, 3);
    const pairs = [];
    for (let i = 0; i < pts.rows; i++) {
      const px = pts.data32F[i * 2],
        py = pts.data32F[i * 2 + 1];
      if (
        st.data[i] &&
        st2.data[i] &&
        err.data32F[i] < 35 &&
        Math.hypot(back.data32F[i * 2] - px, back.data32F[i * 2 + 1] - py) < 1.5
      )
        pairs.push([px, py, next.data32F[i * 2], next.data32F[i * 2 + 1]]);
    }
    if (pairs.length < 5) return null;
    const m = robustSimilarity(pairs);
    if (!m) return null;
    const scale = Math.hypot(m.a, m.b),
      angle = Math.atan2(m.b, m.a);
    if (scale <= 0.8 || scale >= 1.25 || Math.abs(angle) > 0.55) return null;
    const xy = [2 * (m.a * x - m.b * y + m.tx), 2 * (m.b * x + m.a * y + m.ty)];
    if (Math.hypot(xy[0] - head.xy[0], xy[1] - head.xy[1]) > 150) return null;
    return {
      xy,
      major: head.major * scale,
      minor: head.minor * scale,
      angle: head.angle + (angle * 180) / Math.PI,
      flow: true,
    };
  });
}

export function fillRacketGap(cv, pending) {
  const end = pending.length - 1;
  if (!pending[end].racket) return;
  let start = end - 1;
  while (start >= 0 && !pending[start].racket) start--;
  const gap = end - start;
  if (start < 0 || gap < 2 || gap > 9) return;
  const tracks = [];
  for (const [first, last, step] of [
    [start, end, 1],
    [end, start, -1],
  ]) {
    const path = new Map();
    let head = pending[first].racket;
    for (let i = first + step; i !== last + step; i += step) {
      head = predict(cv, pending[i - step].gray, pending[i].gray, head);
      if (!head) return;
      path.set(i, head.xy);
    }
    const target = pending[last].racket.xy;
    if (Math.hypot(head.xy[0] - target[0], head.xy[1] - target[1]) > 22) return;
    tracks.push(path);
  }
  for (let i = start + 1; i < end; i++) {
    const a = tracks[0].get(i),
      b = tracks[1].get(i);
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) <= 22) {
      const t = (i - start) / gap;
      pending[i].racket = {xy: [(1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]], flow: true};
    }
  }
}
