import assert from 'node:assert/strict';
import test from 'node:test';
import {createFeatureOverlay} from '../../demo/app/feature-overlay.js';
import {estimateBall} from '../../demo/app/ball-estimate.js';

test('the optional overlay draws tracked joints, ball and racket in mirrored source coordinates', () => {
  const arcs = [], dashes = [];
  const ctx = {clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {},
    arc(x, y, radius) { arcs.push([x, y, radius]); }, setLineDash(value) { dashes.push(value); }};
  const canvas = {hidden: true, getContext: () => ctx};
  const video = {readyState: 4, videoWidth: 800, videoHeight: 450, currentTime: 1};
  let click;
  const button = {addEventListener(_, fn) {click = fn;}, setAttribute() {}};
  const overlay = createFeatureOverlay(video, canvas, button, {hidden:true});
  const joints = new Float32Array(51);
  joints.set([480, 540, 1], 9*3);
  overlay.reset([{time:1, joints, ball:[960, 540], racket:{xy:[1440, 540], flow:true}}], true);
  overlay.draw(1);
  assert.deepEqual(arcs, []);
  click();
  assert.deepEqual(arcs, [[600,225,3], [400,225,8], [200,225,9]]);
  assert.deepEqual(dashes, [[3,2], []]);
  click();
  assert.equal(canvas.hidden, true);
});

test('ball marker requires a moving, distinct patch and ignores stationary yellow objects', () => {
  function frame(xs) {
    const data = new Uint8ClampedArray(100*80*4);
    for (const x of xs) {
      for (let y = 26; y < 29; y++) {
        for (let dx = 0; dx < 3; dx++) data.set([195,220,60,255], (y*100+x+dx)*4);
      }
    }
    return data;
  }
  const previous = frame([10, 34]);
  assert.equal(estimateBall(previous, previous, 100, 80), null);
  const moving = estimateBall(frame([10, 40]), previous, 100, 80);
  assert.ok(Math.abs(moving.x - .415) < .00001);
  assert.equal(estimateBall(frame([10, 40, 28]), previous, 100, 80), null);
});

test('a pan across a stationary ball produces no marker', () => {
  const width = 100, height = 80;
  function scene(pan) {
    const data = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const sx = x + pan;
        const grey = (sx*17 + y*7 + (sx*y)%81) % 240;
        const pixel = sx >= 40 && sx < 44 && y >= 20 && y < 24 ? [170,220,30,255] : [grey,grey,grey,255];
        data.set(pixel, (y*width + x)*4);
      }
    }
    return data;
  }
  assert.equal(estimateBall(scene(3), scene(0), width, height), null);
});
