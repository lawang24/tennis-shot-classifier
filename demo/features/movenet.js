import spec from '../../model/tennis_rnn/spec.json' with {type: 'json'};

const JOINTS = spec.joints;

export function poseFeatures(points, leftHanded = false) {
  return Float32Array.from(JOINTS.flatMap(i => [points[i * 3], leftHanded ? 1 - points[i * 3 + 1] : points[i * 3 + 1]]));
}

export function trackPose(points, crop, width, height, minHeight = .2) {
  const [x, y, w, h] = crop || [0, 0, width, height], scale = Math.max(w, h);
  const pixels = Array.from({length: 17}, (_, i) => [points[i*3] * scale + y - (scale-h)/2, points[i*3+1] * scale + x - (scale-w)/2]);
  const ys = JOINTS.map(i => pixels[i][0]);
  const confidence = JOINTS.reduce((s, i) => s + points[i*3+2], 0) / JOINTS.length;
  if (!points.every(Number.isFinite) || confidence < .3 || Math.max(...ys)/height < .55 || (Math.max(...ys)-Math.min(...ys))/height < minHeight) return { valid: false, crop: null };
  const lows = [0, 1].map(j => Math.min(...pixels.map(p => p[j])));
  const highs = [0, 1].map(j => Math.max(...pixels.map(p => p[j])));
  const side = Math.floor(Math.max(highs[0]-lows[0], highs[1]-lows[1]) * 1.3);
  if (side < 10 || side >= Math.min(width, height)) return { valid: true, crop: null };
  const clamp = (v, max) => Math.floor(Math.max(0, Math.min(max, v)));
  return { valid: true, crop: [clamp((highs[1]+lows[1]-side)/2, width-side), clamp((highs[0]+lows[0]-side)/2, height-side), side, side] };
}
