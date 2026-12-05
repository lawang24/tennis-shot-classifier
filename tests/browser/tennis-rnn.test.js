import test from 'node:test';
import assert from 'node:assert/strict';
import {classifyWindow} from '../../model/tennis_rnn/classifier.js';
import {poseFeatures, trackPose} from '../../demo/features/movenet.js';
import {detectEvents, decodeTennisRnnScores as decodeScores} from '../../demo/events/events.js';
import {readFileSync} from 'node:fs';

test('browser GRU agrees with Keras for the pinned pretrained weights', () => {
  const {weights} = JSON.parse(readFileSync(new URL('../../benchmarks/tennis-rnn/weights.json', import.meta.url)));
  const {seeds, probabilities} = JSON.parse(readFileSync(new URL('../fixtures/tennis-rnn-parity.json', import.meta.url)));
  seeds.forEach((seed, index) => {
    const sequence = Array.from({length:30}, (_,t) => Float32Array.from({length:26}, (_,j) => ((t*26+j)*17+seed)%101/100));
    const actual = classifyWindow(sequence, weights);
    actual.forEach((p, i) => assert.ok(Math.abs(p-probabilities[index][i]) < 2e-6));
  });
});
test('preserves 13-joint order and reflects only x for left-handers', () => {
  const points = Float32Array.from({length:51}, (_,i) => i/51);
  const original = poseFeatures(points), reflected = poseFeatures(points, true);
  assert.equal(original.length,26);
  assert.equal(original[2], points[15]);
  for(let i=0;i<26;i++) assert.ok(Math.abs(reflected[i] - (i%2 ? 1-original[i] : original[i])) < 1e-7);
});
test('neutral and tracking gaps split runs; serves stay excluded', () => {
  const samples = [{time:1,scores:[0,.999,.001,0]}, {time:1.03,scores:[0,.995,.005,0]},
    {time:1.06,scores:[0,0,1,0]}, {time:4,scores:[0,0,0,1]}, {time:7,scores:[1,0,0,0]}];
  const events = decodeScores(samples,8);
  assert.deepEqual(events.map(e=>e.stroke), ['forehand','unknown','backhand']);
  assert.equal(events[1].include,false);
  assert.deepEqual(decodeScores([],8),[]);
  assert.equal(decodeScores([{time:1,scores:[1,0,0,0]}, {time:4,scores:[1,0,0,0]}],8).length,2);
});
test('invalid or small player poses reset the crop', () => {
  const points = Float32Array.from({length:51}, (_,i) => i%3===2 ? .99 : .5);
  assert.deepEqual(trackPose(points,null,1920,1080),{valid:false,crop:null});
  points[0]=NaN;
  assert.equal(trackPose(points,null,1920,1080).valid,false);
});

test('event selection follows checkpoint class names for three- and four-class GRUs', () => {
  const options = {threshold: .8, minGap: .5, before: 0, after: 0};
  const samples = [{time: 1, scores: [.05, .05, .9]}];
  const events = detectEvents(samples, 3, ['forehand', 'backhand', 'serve'], options);
  assert.deepEqual(events.map(event => event.stroke), ['serve']);
  const background = [{time: 1, scores: [.95, .02, .02, .01]}];
  assert.deepEqual(detectEvents(background, 3, ['no_shot', 'serve', 'backhand', 'forehand'], options), []);
});
