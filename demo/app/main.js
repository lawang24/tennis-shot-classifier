const fileInput = document.querySelector('#file');
const predictionsInput = document.querySelector('#predictions');
const video = document.querySelector('#video');
const runButton = document.querySelector('#run');
const cancelButton = document.querySelector('#cancel');
const progress = document.querySelector('#progress');
const status = document.querySelector('#status');
const results = document.querySelector('#results');
const summary = document.querySelector('#summary');
const shots = document.querySelector('#shots');

let url, active;

function showResults(result) {
  const detected = result.events.filter(event => ['forehand', 'backhand', 'serve'].includes(event.stroke));
  shots.replaceChildren();
  for (const event of detected) {
    const row = document.createElement('li');
    const jump = document.createElement('button');
    jump.type = 'button';
    jump.textContent = `${event.time.toFixed(2)} s · ${event.stroke}`;
    jump.addEventListener('click', () => { video.currentTime = event.time; });
    row.append(jump);
    shots.append(row);
  }
  const details = result.classifiedWindows ? `${detected.length} detected` : 'No tracked windows';
  summary.textContent = `${details} · ${result.model}`;
  results.hidden = false;
}

predictionsInput.addEventListener('change', async () => {
  const file = predictionsInput.files[0], source = fileInput.files[0];
  if (!file || !source) return;
  active?.abort();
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
  video.pause();
  video.removeAttribute('src');
  video.load();
  if (url) URL.revokeObjectURL(url);
  const file = fileInput.files[0];
  url = file ? URL.createObjectURL(file) : undefined;
  if (url) video.src = url;
  video.hidden = !url;
  runButton.disabled = predictionsInput.disabled = !url;
  predictionsInput.value = '';
  cancelButton.hidden = progress.hidden = results.hidden = true;
  const readyMessage = import.meta.env.DEV ? 'Video ready.' : 'Choose the saved CLI predictions for this video.';
  status.textContent = file ? readyMessage : 'Choose a video to get started.';
});

if (import.meta.env.DEV) {
  document.querySelector('#intro').textContent =
    'Find forehands and backhands from the near-court player. Your video stays on this device.';
  document.querySelector('.analysis-controls').hidden = false;
  cancelButton.addEventListener('click', () => active?.abort());
  runButton.addEventListener('click', runAnalysis);
}

async function runAnalysis() {
  const blob = fileInput.files[0];
  if (!blob || active) return;
  const controller = new AbortController();
  active = controller;
  runButton.disabled = true;
  results.hidden = true;
  cancelButton.hidden = progress.hidden = false;
  progress.value = 0;
  const options = {
    blob,
    assetBase: import.meta.env.BASE_URL,
    handedness: document.querySelector('#handedness').value,
    mirrored: document.querySelector('#mirrored').checked,
  };
  try {
    const {analyzeVideo} = await import('../pipeline/media.js');
    if (active !== controller || controller.signal.aborted) return;
    const result = await analyzeVideo(url, options, controller.signal, (message, percent) => {
      if (active !== controller) return;
      status.textContent = message;
      progress.value = percent;
    });
    if (active !== controller) return;
    showResults(result);
    status.textContent = 'Analysis complete.';
  } catch (error) {
    if (active === controller) {
      status.textContent = error.name === 'AbortError' ? 'Analysis canceled.' : error.message;
    }
  } finally {
    if (active === controller) {
      active = undefined;
      runButton.disabled = false;
      cancelButton.hidden = progress.hidden = true;
    }
  }
}
