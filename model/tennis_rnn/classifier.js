// Numeric inference for the pinned Keras reset_after=True GRU. No retraining.
import spec from './spec.json' with {type: 'json'};

export const CLASSES = Object.freeze(spec.classes);
const sigmoid = x => 1 / (1 + Math.exp(-x));

export function classifyWindow(sequence, weights) {
  if (sequence.length !== spec.frames || sequence.some(frame => frame.length !== spec.channels)) throw new Error('Tennis RNN needs 30 × 26 features.');
  let h = new Float32Array(24);
  for (const frame of sequence) {
    const xp = Float32Array.from(weights.bias.slice(0, 72));
    const hp = Float32Array.from(weights.bias.slice(72));
    for (let j = 0; j < 72; j++) {
      let x = xp[j], r = hp[j];
      for (let i = 0; i < 26; i++) x += frame[i] * weights.kernel[i * 72 + j];
      for (let i = 0; i < 24; i++) r += h[i] * weights.recurrent[i * 72 + j];
      xp[j] = x; hp[j] = r;
    }
    const next = new Float32Array(24);
    for (let j = 0; j < 24; j++) {
      const z = sigmoid(xp[j] + hp[j]);
      const r = sigmoid(xp[24 + j] + hp[24 + j]);
      next[j] = z * h[j] + (1 - z) * Math.tanh(xp[48 + j] + r * hp[48 + j]);
    }
    h = next;
  }
  const dense = new Float32Array(8);
  for (let j = 0; j < 8; j++) {
    let sum = weights.denseBias[j];
    for (let i = 0; i < 24; i++) sum += h[i] * weights.denseKernel[i * 8 + j];
    dense[j] = Math.max(0, sum);
  }
  const logits = weights.outputBias.map((b, j) => {
    for (let i = 0; i < 8; i++) b += dense[i] * weights.outputKernel[i * 4 + j];
    return b;
  });
  const peak = Math.max(...logits), exps = logits.map(x => Math.exp(x - peak));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map(x => x / total);
}
