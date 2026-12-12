import assert from 'node:assert/strict';
import test from 'node:test';
import {createAnalysisPreview} from '../../demo/app/analysis-preview.js';
import {createFeatureOverlay} from '../../demo/app/feature-overlay.js';

function fakeCanvas(log) {
  const canvas = {width: 0, height: 0, hidden: true,
    getContext: () => ({drawImage: (source, ...rest) => log?.push([canvas, source.label, ...rest])})};
  return canvas;
}

test('the analysis preview draws the latest captured frame at or before the scored time', () => {
  const drawn = [];
  const target = fakeCanvas(drawn);
  const copies = [];
  const preview = createAnalysisPreview(target, {createCanvas: () => {
    const copy = fakeCanvas();
    copy.label = `copy${copies.length}`;
    copies.push(copy);
    return copy;
  }});
  assert.equal(preview.show(1), false);
  assert.equal(target.hidden, true);
  // A 1600×900 frame is copied at 800×450; frames closer than 0.1 s are skipped.
  for (const time of [0, 0.05, 0.1, 0.2, 0.3]) preview.capture({width: 1600, height: 900, label: `f${time}`}, time);
  assert.equal(copies.length, 4);
  assert.deepEqual([copies[0].width, copies[0].height], [800, 450]);
  assert.equal(preview.show(0.25), true);
  assert.equal(target.hidden, false);
  assert.deepEqual([target.width, target.height], [800, 450]);
  assert.equal(drawn.at(-1)[1], 'copy2');
  // Earlier copies are recycled once a later frame has been shown.
  preview.capture({width: 1600, height: 900}, 0.4);
  assert.equal(copies.length, 4);
  preview.reset();
  assert.equal(target.hidden, true);
  assert.equal(preview.show(10), false);
});

test('the analysis preview bounds its buffer when nothing is shown', () => {
  let created = 0;
  const preview = createAnalysisPreview(fakeCanvas(), {keep: 1, createCanvas: () => (created++, fakeCanvas())});
  for (let time = 0; time < 5; time += 0.1) preview.capture({width: 320, height: 180}, time);
  assert.ok(created <= 12, `created ${created} copies`);
});

test('the feature overlay draws over the preview while the video has no frame loaded', () => {
  const arcs = [];
  const ctx = {clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fill() {},
    arc(x, y, radius) { arcs.push([x, y, radius]); }, setLineDash() {}};
  const canvas = {hidden: false, getContext: () => ctx};
  // iOS Safari: metadata only, stuck seeking.
  const video = {readyState: 1, seeking: true, videoWidth: 800, videoHeight: 450};
  const overlay = createFeatureOverlay(video, canvas, {addEventListener() {}, setAttribute() {}}, {});
  overlay.reset([{time: 1, ball: [960, 540]}]);
  overlay.draw(1);
  assert.deepEqual(arcs, []);
  overlay.draw(1, true);
  assert.deepEqual(arcs, [[400, 225, 8]]);
});
