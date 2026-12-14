import spec from '../../../tennis_shot_classifier/_inference/spec.json' with {type: 'json'};

export const {fps, frames} = spec;
const channels = spec.joints.length * spec.joint_channels.length + spec.object_channels.length;
const jointWidth = spec.joint_channels.length;
const objectStart = spec.joints.length * jointWidth;
const xChannels = [...spec.joints.map((_, i) => i * jointWidth), objectStart, objectStart + 3];

// Reflect the packed classifier input in place. Playback uses the original observations.
export function reflectPlayingHand(input) {
  for (let base = 0; base < input.length; base += channels) {
    // After the nose, COCO joints come in anatomical left/right pairs.
    for (let joint = 1; joint < spec.joints.length; joint += 2) {
      const left = base + joint * jointWidth;
      const right = left + jointWidth;
      for (let c = 0; c < jointWidth; c++) {
        const value = input[left + c];
        input[left + c] = input[right + c];
        input[right + c] = value;
      }
    }
    // The origin is the hip midpoint. Missing observations stay zero.
    for (const offset of xChannels) {
      const x = base + offset;
      if (input[x] !== 0) input[x] = -input[x];
    }
  }
}

// Rows use COCO joint order, with x, y and confidence interleaved.
// Joint channels come first, followed by the seven ball and racket channels.
export function packWindow(rows) {
  const scales = [];
  for (const {joints} of rows) {
    if (!joints || ![5, 6, 11, 12].every((i) => joints[i * 3 + 2] >= 0.3)) continue;
    const torso = Math.hypot(
      (joints[15] + joints[18] - joints[33] - joints[36]) / 2,
      (joints[16] + joints[19] - joints[34] - joints[37]) / 2,
    );
    if (torso > 1) scales.push(torso);
  }
  if (!scales.length) return null;
  scales.sort((a, b) => a - b);
  const middle = scales.length >> 1;
  const scale = scales.length % 2 ? scales[middle] : (scales[middle - 1] + scales[middle]) / 2;
  const window = new Float32Array(rows.length * channels);
  for (const [i, {joints, ball, racket}] of rows.entries()) {
    if (!joints || joints[35] < 0.3 || joints[38] < 0.3) continue;
    const cx = (joints[33] + joints[36]) / 2,
      cy = (joints[34] + joints[37]) / 2;
    const base = i * channels;
    for (let j = 0; j < 17; j++) {
      const confidence = joints[j * 3 + 2];
      if (confidence < 0.3) continue;
      window.set(
        [(joints[j * 3] - cx) / scale, (joints[j * 3 + 1] - cy) / scale, confidence, 1],
        base + j * 4,
      );
    }
    if (ball) window.set([(ball[0] - cx) / scale, (ball[1] - cy) / scale, 1], base + 68);
    if (racket)
      window.set(
        [
          (racket.xy[0] - cx) / scale,
          (racket.xy[1] - cy) / scale,
          Number(!racket.flow),
          Number(!!racket.flow),
        ],
        base + 71,
      );
  }
  return window;
}
