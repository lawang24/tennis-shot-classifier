// Shows the frames being analyzed on a canvas over the video. iOS Safari does
// not load a video's frames until the user starts playback, so seeking the
// <video> during analysis leaves it black there. The analysis decodes every
// frame anyway, so keep a few downscaled copies and draw the one at the time
// whose window is being scored, which trails the newest frame by about a second.
export function createAnalysisPreview(canvas, {
  interval = 0.1,
  maxSide = 800,
  keep = 2,
  createCanvas = () => document.createElement('canvas'),
} = {}) {
  const ctx = canvas.getContext('2d');
  let frames = [], spare = [];

  function release(removed) {
    for (const frame of removed) spare.push(frame.canvas);
  }

  return {
    // Copies the bitmap synchronously, so the caller may transfer or close it afterwards.
    capture(bitmap, time) {
      const last = frames.at(-1);
      if (last && time - last.time < interval - 1e-6) return;
      const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
      const width = Math.round(bitmap.width * scale), height = Math.round(bitmap.height * scale);
      const copy = spare.pop() ?? createCanvas();
      if (copy.width !== width || copy.height !== height) { copy.width = width; copy.height = height; }
      copy.getContext('2d').drawImage(bitmap, 0, 0, width, height);
      frames.push({time, canvas: copy});
      // Bound memory if nothing is shown for a while.
      let stale = 0;
      while (stale < frames.length - 1 && time - frames[stale].time > keep) stale++;
      release(frames.splice(0, stale));
    },
    // Draws the latest captured frame at or before `time`; returns whether one was drawn.
    show(time) {
      let index = -1;
      while (index + 1 < frames.length && frames[index + 1].time <= time + 1e-6) index++;
      if (index < 0) return false;
      const {canvas: frame} = frames[index];
      if (canvas.width !== frame.width || canvas.height !== frame.height) {
        canvas.width = frame.width;
        canvas.height = frame.height;
      }
      ctx.drawImage(frame, 0, 0);
      // Shown times only move forward, so earlier frames are no longer needed.
      release(frames.splice(0, index));
      canvas.hidden = false;
      return true;
    },
    reset() {
      release(frames);
      frames = [];
      canvas.hidden = true;
    },
  };
}
