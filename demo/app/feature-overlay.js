import {sampleAt} from './scores.js';

const bones = [[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
export function createFeatureOverlay(video, canvas, button, key) {
  const ctx = canvas.getContext('2d');
  let poses = [], mirrored = false;

  function clear() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  // `frameShown` means the analysis preview is drawing the frame, not the video.
  function draw(time, frameShown = false) {
    if (canvas.hidden || !video.videoWidth) return;
    if (!frameShown && (video.seeking || video.readyState < 2)) return;
    const scale = Math.min(1, 800 / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.round(video.videoWidth * scale), h = Math.round(video.videoHeight * scale);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    clear();
    const row = sampleAt(poses, time);
    if (!row) return;
    const xPosition = x => (mirrored ? 1-x/1920 : x/1920)*w;
    if (row.joints) {
      const points = Array.from({length:17}, (_, i) => ({
        x:xPosition(row.joints[3*i])/w, y:row.joints[3*i+1]/1080, confidence:row.joints[3*i+2],
      }));
      ctx.beginPath();
      ctx.lineCap = 'round';
      for (const [a, b] of bones) {
        if (points[a].confidence < .3 || points[b].confidence < .3) continue;
        ctx.moveTo(points[a].x*w, points[a].y*h);
        ctx.lineTo(points[b].x*w, points[b].y*h);
      }
      ctx.strokeStyle = '#132d39'; ctx.lineWidth = 4; ctx.stroke();
      ctx.strokeStyle = '#67f1ee'; ctx.lineWidth = 2; ctx.stroke();
      for (const {x, y, confidence} of points) {
        if (confidence < .3) continue;
        ctx.beginPath(); ctx.arc(x*w, y*h, 3, 0, Math.PI*2);
        ctx.fillStyle = '#67f1ee'; ctx.fill();
        ctx.strokeStyle = '#132d39'; ctx.lineWidth = 1; ctx.stroke();
      }
    }
    if (row.ball) {
      ctx.beginPath(); ctx.arc(xPosition(row.ball[0]), row.ball[1]*h/1080, 8, 0, Math.PI*2);
      ctx.strokeStyle = '#252812'; ctx.lineWidth = 4; ctx.stroke();
      ctx.strokeStyle = '#ffed4a'; ctx.lineWidth = 2; ctx.stroke();
    }
    if (row.racket) {
      const [x,y] = row.racket.xy;
      ctx.setLineDash(row.racket.flow ? [3,2] : []);
      ctx.beginPath(); ctx.arc(xPosition(x),y*h/1080,9,0,Math.PI*2);
      ctx.strokeStyle='#301332'; ctx.lineWidth=4; ctx.stroke();
      ctx.strokeStyle='#ff88e2'; ctx.lineWidth=2; ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  button.addEventListener('click', () => {
    const enabled = canvas.hidden;
    canvas.hidden = key.hidden = !enabled;
    button.setAttribute('aria-pressed', String(enabled));
    button.textContent = enabled ? 'Hide features' : 'Show features';
    clear();
    draw(video.currentTime);
  });
  return {
    draw,
    reset(frames = [], isMirrored = false) {
      poses = frames;
      mirrored = isMirrored;
      clear();
    },
  };
}
