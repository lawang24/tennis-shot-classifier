import test from 'node:test';
import assert from 'node:assert/strict';
import {scoreGroundstrokes} from '../../model/training/groundstroke-metrics.mjs';

test('held-out metrics count false calls, missed strokes and untracked windows', () => {
  const references = ['backhand', 'forehand', 'no_shot', 'unsure'].map((label, clip_id) => ({clip_id, label}));
  const runs = [
    {clipId: 0, classifiedWindows: 1, events: [{stroke: 'backhand'}]},
    {clipId: 1, classifiedWindows: 0, events: []},
    {clipId: 2, classifiedWindows: 1, events: [{stroke: 'forehand'}, {stroke: 'backhand'}]},
    {clipId: 3, classifiedWindows: 0, events: []},
  ];
  const metrics = scoreGroundstrokes(references, runs);
  assert.equal(metrics.correct, 2);
  assert.equal(metrics.trackingFailures, 2);
  assert.equal(metrics.confusion.no_shot.mixed, 1);
  assert.equal(metrics.perClass.forehand.falseNegatives, 1);
  assert.equal(metrics.perClass.forehand.falsePositives, 1);
  assert.equal(metrics.perClass.backhand.falsePositives, 1);
  assert.equal(metrics.perClass.backhand.recall, 1);
  assert.equal(metrics.perClass.backhand.precision, 0.5);
  assert.throws(() => scoreGroundstrokes(references, runs.slice(1)), /exactly one/);
  assert.throws(() => scoreGroundstrokes(references, [runs[1], ...runs.slice(1)]), /exactly one/);
  assert.throws(() => scoreGroundstrokes(references, [{...runs[0], error: 'failed'}, ...runs.slice(1)]), /Invalid inference/);
});
