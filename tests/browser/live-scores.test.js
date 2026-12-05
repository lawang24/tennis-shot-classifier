import assert from 'node:assert/strict';
import test from 'node:test';
import {createStrokeCounter, createPlaybackCounter, displayedShots, sampleAt} from '../../demo/app/scores.js';
import {detectEvents} from '../../demo/events/events.js';
import {detectOptions} from '../../demo/pipeline/fused/config.js';
import manifest from '../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};

test('a centered score follows the playhead without spanning tracking gaps', () => {
  const samples = [{time: 1}, {time: 1 + 1/30}, {time: 4}];
  assert.equal(sampleAt(samples, 1.03), samples[1]);
  assert.equal(sampleAt(samples, 1.001), samples[0]);
  for (const time of [0, 1.1, 3.97, 5]) assert.equal(sampleAt(samples, time), null);
  assert.equal(sampleAt([], 1), null);
});

test('live totals match the final decoder for each prefix and batch size', () => {
  // A strong early peak competes across classes. Later peaks may share a class.
  const marks = [[0, 0, .99], [1, 0, .993], [2, 2, 1], [3, 1, .995],
    [12, 3, .998], [80, 1, .999], [150, 0, .999], [215, 0, .999]];
  const samples = marks.map(([frame, label, score]) => {
    const scores = [0, 0, 0, 0];
    scores[label] = score;
    return {time: frame / 30, scores};
  });
  for (const step of [1, 2, 5, 8]) {
    const count = createStrokeCounter();
    for (let end = 0; end < samples.length + step; end += step) {
      const prefix = samples.slice(0, end);
      const events = displayedShots(detectEvents(prefix, 10, manifest.classes, detectOptions));
      const expected = {forehand: 0, backhand: 0, serve: 0};
      for (const {stroke} of events) expected[stroke]++;
      assert.deepEqual(count(prefix, 10), expected);
    }
  }
});

test('fused live counts include serves and suppress close peaks across stroke classes', () => {
  const classes = ['forehand', 'backhand', 'serve', 'no_shot'];
  const count = createStrokeCounter(classes, detectOptions);
  const samples = [
    {time: 1, scores: [.96, 0, 0, .04]},
    {time: 1.1, scores: [0, 0, 0, 1]},
    {time: 1.4, scores: [0, 0, .99, .01]},
    {time: 4, scores: [0, .97, 0, .03]},
  ];
  for (let i=0; i<=samples.length; i++) {
    const prefix = samples.slice(0, i);
    const events = detectEvents(prefix, 8, classes, detectOptions);
    assert.deepEqual(count(prefix, 8), createPlaybackCounter(events)(8));
  }
  assert.deepEqual(detectEvents(samples, 8, classes, detectOptions).map(e => e.stroke), ['serve', 'backhand']);
});

test('playback tallies follow seeks and include events at the selected time', () => {
  const count = createPlaybackCounter([
    {time: 4, stroke: 'serve'}, {time: 2, stroke: 'unknown'}, {time: 1, stroke: 'forehand'},
  ]);
  assert.deepEqual(count(4), {forehand: 1, backhand: 0, serve: 1});
  assert.deepEqual(count(0), {forehand: 0, backhand: 0, serve: 0});
  assert.deepEqual(count(2), {forehand: 1, backhand: 0, serve: 0});
});
