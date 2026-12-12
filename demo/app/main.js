import {createFeatureOverlay} from './feature-overlay.js';
import {createAnalysisPreview} from './analysis-preview.js';
import manifest from '../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};
import {detectOptions, centerDelay} from '../pipeline/fused/config.js';
import {createStrokeCounter, createPlaybackCounter, displayedShots, sampleAt} from './scores.js';
import './feedback.js';

const fileInput = document.querySelector('#file');
const sampleButton = document.querySelector('#sample');
const downloadButton = document.querySelector('#download-results');
let completedReport;
const video = document.querySelector('#video');
const player = document.querySelector('#player');
const overlay = createFeatureOverlay(video, document.querySelector('#features'),
  document.querySelector('#toggle-features'), document.querySelector('#feature-key'));
const preview = createAnalysisPreview(document.querySelector('#analysis-frame'));
const mirrored = document.querySelector('#mirrored');
const playingHand = document.querySelector('#playing-hand');
const cancelButton = document.querySelector('#cancel');
const progress = document.querySelector('#progress');
const status = document.querySelector('#status');
const keepOpen = document.querySelector('#keep-open');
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

let videoFile, url, active, samples = [], lastSample, playbackCounts;

// Keep the screen on during analysis: mobile browsers pause a page when the screen locks.
// The browser drops the lock whenever the tab is hidden, so take it again on return.
let wakeLock;
async function holdWakeLock() {
  if (!active || wakeLock || document.visibilityState !== 'visible' || !navigator.wakeLock) return;
  try {
    const lock = await navigator.wakeLock.request('screen');
    if (!active) return lock.release();
    wakeLock = lock;
    lock.addEventListener('release', () => { if (wakeLock === lock) wakeLock = undefined; });
  } catch { /* Not allowed here, e.g. in low-power mode. */ }
}
function releaseWakeLock() {
  wakeLock?.release().catch(() => {});
  wakeLock = undefined;
}
document.addEventListener('visibilitychange', holdWakeLock);

// Load the trackers and stroke model while the user picks a video.
const analysis = import('../pipeline/fused/analyze.js');
analysis.then(({prepareRuntime}) => prepareRuntime(import.meta.env.BASE_URL), () => {});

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
  completedReport = undefined;
  downloadButton.disabled = true;
  overlay.reset();
  preview.reset();
  results.hidden = shotLog.hidden = true;
  shotLog.open = false;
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

function renderFrame(time, frameShown = false) {
  if (!results.hidden) {
    playhead.textContent = clockTime(time);
    if (playbackCounts) renderCounts(playbackCounts(time));
    renderScores(time);
  }
  overlay.draw(time, frameShown);
}

// During analysis the progress callback drives the panel and the preview canvas.
const renderVideoFrame = () => { if (!active) renderFrame(video.currentTime); };
video.addEventListener('loadeddata', renderVideoFrame);
video.addEventListener('seeked', renderVideoFrame);
video.addEventListener('timeupdate', () => {
  if (!video.seeking && (video.paused || !video.requestVideoFrameCallback)) renderVideoFrame();
});

// During playback the displayed frame provides finer timing than timeupdate.
if (video.requestVideoFrameCallback) {
  const paint = (_, frame) => {
    if (!active && !video.paused && !video.seeking) renderFrame(frame.mediaTime);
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
    jump.addEventListener('click', () => {
      video.currentTime = event.time;
      renderFrame(video.currentTime);
    });
    row.append(jump);
    shots.append(row);
  }
  summary.textContent = result.classifiedWindows ? result.model : `No tracked windows · ${result.model}`;
  results.hidden = shotLog.hidden = false;
  renderFrame(video.currentTime);
}

downloadButton.addEventListener('click', () => {
  if (!completedReport) return;
  const json = JSON.stringify(completedReport, (_, value) =>
    ArrayBuffer.isView(value) ? Array.from(value) : value);
  const href = URL.createObjectURL(new Blob([json], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = href;
  link.download = completedReport.source.replace(/\.[^.]+$/, '') + '-predictions.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  // Allow the same file to be opened again after a canceled or failed run.
  fileInput.value = '';
  if (file) openVideo(file);
});

// A minute of practice filmed from behind a right-handed near player.
const sampleName = 'Sample practice.mp4';
sampleButton.addEventListener('click', async () => {
  sampleButton.disabled = true;
  status.textContent = 'Downloading sample video…';
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}samples/practice.mp4`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const file = new File([await response.blob()], sampleName, {type: 'video/mp4'});
    playingHand.value = 'right';
    mirrored.checked = false;
    openVideo(file);
  } catch (error) {
    status.textContent = `Could not load the sample video (${error.message}).`;
  } finally {
    sampleButton.disabled = false;
  }
});
// The button stays disabled in the HTML until this script can handle a click.
sampleButton.disabled = false;

function openVideo(file) {
  videoFile = file;
  if (url) URL.revokeObjectURL(url);
  url = URL.createObjectURL(file);
  video.src = url;
  sourceName.textContent = file.name;
  document.querySelector('#selected-file').textContent = file.name;
  player.hidden = false;
  runAnalysis();
}

cancelButton.addEventListener('click', () => active?.abort());
mirrored.addEventListener('change', runAnalysis);
playingHand.addEventListener('change', runAnalysis);

async function runAnalysis() {
  if (!videoFile) return;
  active?.abort();
  const controller = new AbortController();
  active = controller;
  clearPanel();
  video.pause();
  video.currentTime = 0;
  video.controls = false;
  status.textContent = 'Starting analysis…';
  results.hidden = probabilities.hidden = false;
  summary.textContent = `${manifest.model}`;
  renderScores(0);
  let countStrokes = createStrokeCounter(manifest.classes, detectOptions);
  let lastPreview = -Infinity;
  cancelButton.hidden = progress.hidden = keepOpen.hidden = false;
  progress.value = 0;
  holdWakeLock();
  const options = {
    blob: videoFile,
    assetBase: import.meta.env.BASE_URL,
    mirrored: mirrored.checked,
    leftHanded: playingHand.value === 'left',
    preview: (bitmap, time) => { if (active === controller) preview.capture(bitmap, time); },
  };
  try {
    const {analyzeVideo} = await analysis;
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
        preview.reset();
        countStrokes = createStrokeCounter(manifest.classes, detectOptions);
        lastSample = undefined;
        lastPreview = -Infinity;
        renderScores(0);
      }
      renderCounts(countStrokes(samples, update.duration));
      // Show the window being scored, which is centered about a second behind the newest frame.
      const now = performance.now();
      if (now - lastPreview >= 100) {
        lastPreview = now;
        const center = Math.max(0, update.time - centerDelay);
        renderFrame(center, preview.show(center));
      }
    });
    if (active !== controller) return;
    samples = result.samples;
    showResults(result);
    completedReport = {source: videoFile.name, leftHanded: options.leftHanded, mirrored: options.mirrored, ...result};
    downloadButton.disabled = false;
    const first = displayedShots(result.events)[0];
    // iOS Safari does not finish this seek until playback starts, so render without waiting for 'seeked'.
    video.currentTime = first?.time ?? 0;
    renderFrame(video.currentTime);
    status.textContent = 'Analysis complete.';
  } catch (error) {
    if (active === controller) {
      clearPanel();
      status.textContent = error.name === 'AbortError' ? 'Analysis canceled.' : error.message;
    }
  } finally {
    if (active === controller) {
      active = undefined;
      preview.reset();
      video.controls = true;
      cancelButton.hidden = progress.hidden = keepOpen.hidden = true;
      releaseWakeLock();
    }
  }
}
