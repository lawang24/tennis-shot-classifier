import {createFeatureOverlay} from './feature-overlay.js';
import manifest from '../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};
import {detectOptions, centerDelay} from '../pipeline/fused/config.js';
import {createStrokeCounter, createPlaybackCounter, displayedShots, sampleAt} from './scores.js';

const fileInput = document.querySelector('#file');
const predictionsInput = document.querySelector('#predictions');
const video = document.querySelector('#video');
const player = document.querySelector('#player');
const overlay = createFeatureOverlay(video, document.querySelector('#features'),
  document.querySelector('#toggle-features'), document.querySelector('#feature-key'));
const runButton = document.querySelector('#run');
const cancelButton = document.querySelector('#cancel');
const progress = document.querySelector('#progress');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const summary = document.querySelector('#summary');
const shots = document.querySelector('#shots');

const count = document.querySelector('#count');
const probabilities = document.querySelector('#probabilities');
const scoreTime = document.querySelector('#score-time');
const scoreRows = document.querySelector('#score-rows');

const shotLog = document.querySelector('#shot-log');
const playhead = document.querySelector('#playhead');
const sourceName = document.querySelector('#source-name');
const tallyRows = [...document.querySelectorAll('.tallies [data-stroke]')].map(row => ({
  stroke: row.dataset.stroke, value: row.querySelector('dd'),
}));
const threshold = `${100 * detectOptions.threshold}%`;
scoreRows.style.setProperty('--threshold', threshold);
document.querySelector('#threshold-key').textContent = `${threshold} stroke threshold`;

const bars = manifest.classes.map(name => {
  const row = document.createElement('div');
  row.className = 'score-row';
  row.dataset.stroke = name;
  const label = document.createElement('span');
  label.textContent = name === 'no_shot' ? 'No shot' : name[0].toUpperCase() + name.slice(1);
  const bar = document.createElement('progress');
  bar.max = 1;
  bar.setAttribute('aria-label', label.textContent);
  const value = document.createElement('span');
  const track = document.createElement('div');
  track.className = 'score-track';
  track.append(bar);
  row.append(label, value, track);
  scoreRows.append(row);
  return {bar, value};
});

let url, active, samples = [], lastSample, playbackCounts;

function clockTime(time) {
  const hundredths = Math.floor(time * 100);
  const minutes = Math.floor(hundredths / 6000);
  const seconds = String(Math.floor(hundredths / 100) % 60).padStart(2, '0');
  return `${minutes}:${seconds}.${String(hundredths % 100).padStart(2, '0')}`;
}

function renderCounts(counts) {
  for (const {stroke, value} of tallyRows) {
    const next = String(counts[stroke]);
    if (value.textContent !== next) value.textContent = next;
  }
}

function renderScores(time) {
  if (results.hidden || probabilities.hidden) return;
  const sample = sampleAt(samples, time);
  if (sample === lastSample) return;
  lastSample = sample;
  scoreTime.textContent = sample ? `Window centered at ${sample.time.toFixed(2)} s` : 'No scored window at this time';
  for (const [index, {bar, value}] of bars.entries()) {
    const score = sample?.scores[index];
    bar.value = score ?? 0;
    value.textContent = sample ? `${(score * 100).toFixed(1)}%` : '—';
    bar.setAttribute('aria-valuetext', sample ? value.textContent : 'Unavailable');
  }
}

function clearPanel() {
  overlay.reset();
  results.hidden = shotLog.hidden = true;
  playbackCounts = undefined;
  renderCounts({forehand: 0, backhand: 0, serve: 0});
  playhead.textContent = clockTime(0);
  probabilities.hidden = true;
  samples = [];
  lastSample = undefined;
  shots.replaceChildren();
  count.textContent = '0';
  summary.textContent = '';
  video.controls = true;
}

function renderFrame(time) {
  if (!results.hidden) {
    playhead.textContent = clockTime(time);
    if (playbackCounts) renderCounts(playbackCounts(time));
    renderScores(time);
  }
  overlay.draw(time);
}

video.addEventListener('loadeddata', () => renderFrame(video.currentTime));
video.addEventListener('seeked', () => renderFrame(video.currentTime));
video.addEventListener('timeupdate', () => {
  if (!video.seeking && (video.paused || !video.requestVideoFrameCallback)) renderFrame(video.currentTime);
});

// During playback the displayed frame provides finer timing than timeupdate.
if (video.requestVideoFrameCallback) {
  const paint = (_, frame) => {
    if (!video.paused && !video.seeking) renderFrame(frame.mediaTime);
    video.requestVideoFrameCallback(paint);
  };
  video.requestVideoFrameCallback(paint);
}

function showResults(result) {
  const detected = displayedShots(result.events);
  playbackCounts = createPlaybackCounter(detected);
  count.textContent = String(detected.length);
  shots.replaceChildren();
  for (const event of detected) {
    const row = document.createElement('li');
    const jump = document.createElement('button');
    jump.type = 'button';
    jump.dataset.stroke = event.stroke;
    jump.textContent = `${clockTime(event.time)} · ${event.stroke}`;
    jump.addEventListener('click', () => { video.currentTime = event.time; });
    row.append(jump);
    shots.append(row);
  }
  summary.textContent = result.classifiedWindows ? result.model : `No tracked windows · ${result.model}`;
  results.hidden = shotLog.hidden = false;
  renderFrame(video.currentTime);
}

predictionsInput.addEventListener('change', async () => {
  const file = predictionsInput.files[0], source = fileInput.files[0];
  if (!file || !source) return;
  active?.abort();
  clearPanel();
  const controller = new AbortController();
  active = controller;
  try {
    const report = JSON.parse(await file.text());
    if (active !== controller) return;
    if (report.source && report.source !== source.name) {
      throw new Error(`Choose the source video for these predictions: ${report.source}`);
    }
    if (typeof report.model !== 'string' || !Number.isInteger(report.classifiedWindows) ||
        report.classifiedWindows < 0 || !Array.isArray(report.events) ||
        !report.events.every(e => e && Number.isFinite(e.time) && e.time >= 0 && typeof e.stroke === 'string')) {
      throw new Error('Choose a predictions JSON file produced by the Python CLI.');
    }
    showResults(report);
    status.textContent = 'Showing saved predictions.';
  } catch (error) {
    if (active === controller) {
      results.hidden = true;
      status.textContent = error.message;
    }
  } finally {
    if (active === controller) {
      active = undefined;
      runButton.disabled = false;
      cancelButton.hidden = progress.hidden = true;
      predictionsInput.value = '';
    }
  }
});

fileInput.addEventListener('change', () => {
  active?.abort();
  active = undefined;
  clearPanel();
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (url) URL.revokeObjectURL(url);
  const file = fileInput.files[0];
  sourceName.textContent = file?.name ?? '';
  url = file ? URL.createObjectURL(file) : undefined;
  if (url) video.src = url;
  player.hidden = !url;
  runButton.disabled = predictionsInput.disabled = !url;
  predictionsInput.value = '';
  cancelButton.hidden = progress.hidden = results.hidden = true;
  status.textContent = file ? 'Video ready.' : 'Choose a video to get started.';
});

cancelButton.addEventListener('click', () => active?.abort());
runButton.addEventListener('click', runAnalysis);

async function runAnalysis() {
  const blob = fileInput.files[0];
  if (!blob || active) return;
  const controller = new AbortController();
  active = controller;
  clearPanel();
  video.pause();
  video.currentTime = 0;
  video.controls = false;
  runButton.disabled = true;
  results.hidden = probabilities.hidden = false;
  summary.textContent = `${manifest.model}`;
  renderScores(0);
  let countStrokes = createStrokeCounter(manifest.classes, detectOptions);
  let lastPreview = -Infinity;
  cancelButton.hidden = progress.hidden = false;
  progress.value = 0;
  const options = {
    blob,
    assetBase: import.meta.env.BASE_URL,
    mirrored: document.querySelector('#mirrored').checked,
  };
  try {
    const {analyzeVideo} = await import('../pipeline/fused/analyze.js');
    if (active !== controller) return;
    controller.signal.throwIfAborted();
    const result = await analyzeVideo(url, options, controller.signal, (message, percent, update) => {
      if (active !== controller || controller.signal.aborted) return;
      status.textContent = message;
      progress.value = percent;
      if (!update) return;
      if (samples !== update.samples) {
        // A compatibility-reader retry restarts tracking at frame zero.
        samples = update.samples;
        overlay.reset(update.poses, options.mirrored);
        countStrokes = createStrokeCounter(manifest.classes, detectOptions);
        lastSample = undefined;
        lastPreview = -Infinity;
        video.currentTime = 0;
        renderScores(0);
      }
      renderCounts(countStrokes(samples, update.duration));
      const now = performance.now();
      if (!video.seeking && now - lastPreview >= 100) {
        const center = Math.max(0, update.time - centerDelay);
        if (Math.abs(video.currentTime - center) > 0.001) video.currentTime = center;
        lastPreview = now;
      }
    });
    if (active !== controller) return;
    samples = result.samples;
    showResults(result);
    const first = displayedShots(result.events)[0];
    video.currentTime = first?.time ?? 0;
    renderScores(video.currentTime);
    status.textContent = 'Analysis complete.';
  } catch (error) {
    if (active === controller) {
      clearPanel();
      status.textContent = error.name === 'AbortError' ? 'Analysis canceled.' : error.message;
    }
  } finally {
    if (active === controller) {
      active = undefined;
      video.controls = true;
      runButton.disabled = false;
      cancelButton.hidden = progress.hidden = true;
    }
  }
}
