// Display-only estimate from consecutive preview frames. A moving yellow-green
// patch must be compact and distinct from competing patches to earn a marker.
function cameraOffset(current, previous, width, height) {
  // Align the background on a sparse grid. Capping each difference limits
  // the influence of the moving player and the ball on the estimated pan.
  const step = Math.max(3, Math.floor(Math.min(width, height) / 22));
  const margin = Math.max(1, Math.floor(Math.min(width, height) / 9));
  let best = Infinity, bestX = 0, bestY = 0;
  function compare(dx, dy) {
    let error = 0;
    for (let y = margin; y < height - margin; y += step) {
      for (let x = margin; x < width - margin; x += step) {
        const i = (y * width + x) * 4 + 1;
        error += Math.min(36, Math.abs(current[i] - previous[i + (dy * width + dx) * 4]));
      }
    }
    if (error < best) { best = error; bestX = dx; bestY = dy; }
  }
  compare(0, 0);
  if (best > 0) {
    const stride = Math.max(1, Math.floor(margin / 7));
    const limit = Math.floor(margin / stride) * stride;
    for (let dy = -limit; dy <= limit; dy += stride) {
      for (let dx = -limit; dx <= limit; dx += stride) compare(dx, dy);
    }
    const cx = bestX, cy = bestY;
    for (let dy = Math.max(-margin, cy-stride); dy <= Math.min(margin, cy+stride); dy++) {
      for (let dx = Math.max(-margin, cx-stride); dx <= Math.min(margin, cx+stride); dx++) compare(dx, dy);
    }
  }
  return {x:bestX, y:bestY};
}

function movingPatches(current, previous, width, height, dx, dy) {
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < mask.length; i++) {
    const p = i * 4;
    const r = current[p], g = current[p + 1], b = current[p + 2];
    const chroma = g - b;
    if (g < 130 || r < 60 || g < r - 12 || chroma < 48) continue;
    const x = i % width + dx, y = Math.floor(i / width) + dy;
    if (x < 0 || x >= width || y < 0 || y >= height) continue;
    const q = (y * width + x) * 4;
    const gain = chroma - (previous[q+1] - previous[q+2]);
    if (gain >= 22) mask[i] = 1;
  }

  const patches = [];
  const maxDiameter = Math.max(5, Math.ceil(width * .024));
  const queue = [];
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i]) continue;
    queue.length = 0;
    queue.push(i);
    mask[i] = 0;
    let left = width, right = 0, top = height, bottom = 0, xSum = 0, ySum = 0, color = 0;
    for (let j = 0; j < queue.length; j++) {
      const pos = queue[j], x = pos % width, y = Math.floor(pos / width);
      left = Math.min(left, x); right = Math.max(right, x);
      top = Math.min(top, y); bottom = Math.max(bottom, y);
      xSum += x; ySum += y;
      const p = pos * 4;
      color += current[p+1] - current[p+2];
      for (let ny = Math.max(0,y-1); ny <= Math.min(height-1,y+1); ny++) {
        for (let nx = Math.max(0,x-1); nx <= Math.min(width-1,x+1); nx++) {
          const neighbor = ny*width + nx;
          if (mask[neighbor]) { mask[neighbor] = 0; queue.push(neighbor); }
        }
      }
    }
    const w = right-left+1, h = bottom-top+1, area = queue.length;
    if (area < 3 || Math.max(w,h) > maxDiameter || Math.max(w,h) > 3*Math.min(w,h) || area < w*h*.45) continue;
    // A player moving across foliage can reveal saturated pixels. Require
    // the patch to stand out from its surroundings in the current frame too.
    const cx = Math.round(xSum / area), cy = Math.round(ySum / area);
    const radius = Math.max(w, h);
    let surround = 0, neighbors = 0;
    for (const dx of [-radius, 0, radius]) {
      for (const dy of [-radius, 0, radius]) {
        const x = cx + dx, y = cy + dy;
        if ((!dx && !dy) || x < 0 || y < 0 || x >= width || y >= height) continue;
        const p = (y * width + x) * 4;
        surround += current[p+1] - current[p+2];
        neighbors++;
      }
    }
    const contrast = color / area - surround / neighbors;
    if (contrast < 42) continue;
    const strength = contrast * Math.sqrt(area);
    if (strength > 115) {
      patches.push({x:(xSum/area + .5)/width, y:(ySum/area + .5)/height, area, chroma:color/area, strength});
    }
  }
  return patches;
}

export function estimateBall(current, previous, width, height, elapsed = 1/30) {
  const pan = cameraOffset(current, previous, width, height);
  const arrivals = movingPatches(current, previous, width, height, pan.x, pan.y);
  if (!arrivals.length) return null;
  // Require a similar patch to have left a nearby position. A patch that
  // merely appears as the player uncovers the background is insufficient.
  const departures = movingPatches(previous, current, width, height, -pan.x, -pan.y);
  const maxTravel = Math.max(10, width * elapsed * 1.8);
  const matches = arrivals.filter(ball => departures.some(prior =>
    Math.hypot((ball.x-prior.x)*width + pan.x, (ball.y-prior.y)*height + pan.y) <= maxTravel &&
    Math.max(ball.area, prior.area) <= 4 * Math.min(ball.area, prior.area) &&
    Math.abs(ball.chroma - prior.chroma) < 45
  ));
  matches.sort((a, b) => b.strength - a.strength);
  if (!matches.length || (matches[1] && matches[0].strength < 1.5 * matches[1].strength)) return null;
  return matches[0];
}
