import test from 'node:test';
import assert from 'node:assert/strict';
import {detectEvents} from '../../demo/events/events.js';

test('event selection follows checkpoint class names for three- and four-class GRUs', () => {
  const options = {threshold: .8, minGap: .5, before: 0, after: 0};
  const samples = [{time: 1, scores: [.05, .05, .9]}];
  const events = detectEvents(samples, 3, ['forehand', 'backhand', 'serve'], options);
  assert.deepEqual(events.map(event => event.stroke), ['serve']);
  const background = [{time: 1, scores: [.95, .02, .02, .01]}];
  assert.deepEqual(detectEvents(background, 3, ['no_shot', 'serve', 'backhand', 'forehand'], options), []);
});
