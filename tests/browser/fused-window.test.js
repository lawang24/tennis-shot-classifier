import assert from 'node:assert/strict';
import test from 'node:test';
import {packWindow, reflectPlayingHand} from '../../demo/pipeline/fused/window.js';

function observation(torso, flow) {
  const joints = new Float32Array(51);
  for (const [i, x, y] of [[5, 90, 200-torso], [6, 110, 200-torso], [11, 90, 200], [12, 110, 200]]) {
    joints.set([x, y, 1], i*3);
  }
  return {joints, ball: [120, 240], racket: {xy: [80, 240], flow}};
}

test('fused inputs use median torso length and distinguish detected and flow-tracked rackets', () => {
  const rows = [observation(10, false), observation(30, true), observation(50, false)];
  rows[2].joints[35] = .2;
  const input = packWindow(rows);
  assert.equal(input.length, 3 * 75);
  assert.deepEqual(Array.from(input.slice(5*4, 6*4)), [-.5, -.5, 1, 1]);
  assert.deepEqual(Array.from(input.slice(68, 75)), [1, 2, 1, -1, 2, 1, 0]);
  assert.deepEqual(Array.from(input.slice(75 + 68, 150)), [1, 2, 1, -1, 2, 0, 1]);
  assert.ok(input.subarray(150).every(value => value === 0));
  assert.equal(packWindow([rows[2], {joints: null}]), null);
});

test('left-handed input reflects the tracked motion and exchanges anatomical joint channels', () => {
  const row = observation(20, true);
  row.joints.set([95, 165, 1], 0); // Nose is unpaired.
  row.joints.set([70, 180, .75], 9 * 3); // Only the left wrist is visible.
  const rows = [row, {joints: null}];
  const original = packWindow(rows);
  const input = original.slice();
  reflectPlayingHand(input);

  assert.deepEqual(Array.from(input.slice(0, 4)), [.25, -1.75, 1, 1]);
  assert.deepEqual(Array.from(input.slice(9 * 4, 11 * 4)), [0, 0, 0, 0, 1.5, -1, .75, 1]);
  assert.deepEqual(Array.from(input.slice(68, 75)), [-1, 2, 1, 1, 2, 0, 1]);
  assert.deepEqual(input.subarray(75), new Float32Array(75));
  assert.deepEqual(packWindow(rows), original);
  reflectPlayingHand(input);
  assert.deepEqual(input, original);
});
