import {CLASSES} from '../../model/tennis_rnn/classifier.js';

export const TENNIS_RNN_OPTIONS = Object.freeze({threshold: .98, minGap: 2, before: 1.2, after: .9});

export function detectEvents(samples, duration, classes, {threshold, minGap, before, after}, fps = 30) {
  const candidates = []; let run = null, previous = null;
  const finish = () => { if (run) candidates.push(run); run = null; };
  for (const {time, scores} of samples) {
    if (scores.length !== classes.length || !scores.every(Number.isFinite)) {
      throw new Error('Expected one finite probability per output class.');
    }
    const score = Math.max(...scores), label = classes[scores.indexOf(score)];
    if (label === 'neutral' || label === 'no_shot' || score <= threshold) { finish(); previous = null; continue; }
    if (run && (run.label !== label || time - previous > 1.5/fps)) finish();
    if (!run || score > run.score) run = {time, label, score};
    previous = time;
  }
  finish();
  const selected = [];
  for (const e of candidates.sort((a,b) => b.score-a.score)) if (selected.every(other => Math.abs(other.time-e.time) >= minGap)) selected.push(e);
  const round = t => Math.round(t * 1000) / 1000;
  return selected.sort((a,b) => a.time-b.time).map(({time, label, score}, i) => ({
    id: i+1, time: round(time), start: round(Math.max(0, time-before)), end: round(Math.min(duration, time+after)),
    stroke: label, score,
  }));
}

export function decodeTennisRnnScores(samples, duration, options = {}) {
  const events = detectEvents(samples, duration, CLASSES, {...TENNIS_RNN_OPTIONS, ...options});
  return events.map(event => ({
    ...event, stroke: event.stroke === 'serve' ? 'unknown' : event.stroke,
    include: event.stroke !== 'serve', reason: `Tennis RNN: ${event.stroke}; 30-frame MoveNet sequence`,
  }));
}
