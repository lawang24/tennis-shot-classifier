import manifest from '../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};
import {fps} from '../pipeline/fused/window.js';
import {detectOptions} from '../pipeline/fused/config.js';
import {detectEvents} from '../events/events.js';

export const displayedShots = events => events.filter(event => ['forehand', 'backhand', 'serve'].includes(event.stroke));

export function sampleAt(samples, time) {
  let low = 0, high = samples.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (samples[mid].time < time) low = mid + 1;
    else high = mid;
  }
  const before = samples[low - 1], after = samples[low];
  const nearest = before && (!after || time - before.time < after.time - time) ? before : after;
  // Only display the closest scored frame. Tracking gaps have no probability.
  return nearest && Math.abs(nearest.time - time) <= 0.5 / fps + 1e-6 ? nearest : null;
}

const emptyCounts = () => ({forehand: 0, backhand: 0, serve: 0});

export function createPlaybackCounter(events) {
  const counts = emptyCounts();
  const timeline = displayedShots(events).sort((a, b) => a.time - b.time).map(({time, stroke}) => {
    counts[stroke]++;
    return {time, counts: {...counts}};
  });
  return time => {
    let low = 0, high = timeline.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (timeline[mid].time <= time) low = mid + 1;
      else high = mid;
    }
    return timeline[low - 1]?.counts ?? emptyCounts();
  };
}

export function createStrokeCounter(classes = manifest.classes, options = detectOptions) {
  let scanned = 0, first = 0, last = -1;
  const settled = emptyCounts();
  let pending = emptyCounts();
  return (samples, duration) => {
    const countGroup = () => {
      const group = samples.slice(first, last + 1);
      const events = detectEvents(group, duration, classes, options);
      const tally = emptyCounts();
      for (const event of displayedShots(events)) tally[event.stroke]++;
      return tally;
    };
    let changed = false;
    for (; scanned < samples.length; scanned++) {
      const sample = samples[scanned];
      const peak = Math.max(...sample.scores);
      if (peak <= options.threshold || ['neutral', 'no_shot'].includes(classes[sample.scores.indexOf(peak)])) continue;
      // Peaks separated by this gap cannot suppress each other. Only the
      // latest group can still change as new windows arrive.
      if (last < 0 || sample.time - samples[last].time >= options.minGap) {
        if (last >= 0) {
          const finished = countGroup();
          for (const stroke of Object.keys(settled)) settled[stroke] += finished[stroke];
        }
        first = scanned;
      }
      last = scanned;
      changed = true;
    }
    if (changed) pending = countGroup();
    return {
      forehand: settled.forehand + pending.forehand,
      backhand: settled.backhand + pending.backhand,
      serve: settled.serve + pending.serve,
    };
  };
}
