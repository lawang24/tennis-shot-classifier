import {ALL_FORMATS, BlobSource, Input, VideoSampleSink} from 'mediabunny';
import {waitForMedia} from '../media.js';

export class VideoReadError extends Error {}

export async function sourceDuration(blob, video) {
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  const input = new Input({source: new BlobSource(blob), formats: ALL_FORMATS});
  try {
    // Some MediaRecorder WebMs omit duration from the container header.
    const duration = await input.computeDuration();
    if (Number.isFinite(duration) && duration > 0) return duration;
    throw new Error('The video has no finite duration.');
  } finally {
    input.dispose();
  }
}

async function* decodedSamples(track, signal) {
  const sink = new VideoSampleSink(track);
  for await (const sample of sink.samples()) {
    try {
      signal.throwIfAborted();
      yield sample;
    } finally {
      sample.close();
    }
  }
}

// Keep the two preceding native frames for TrackNet, even when the classifier
// skips a source frame. At lower source rates observations are repeated.
export async function* nativeFrames(blob, video, duration, signal, useWebCodecs) {
  const input = new Input({source: new BlobSource(blob), formats: ALL_FORMATS});
  let rate = 30;
  try {
    let track;
    try {
      track = await input.getPrimaryVideoTrack();
    } catch {
      /* Try the browser's native reader below. */
    }
    if (
      useWebCodecs &&
      track &&
      typeof VideoDecoder !== 'undefined' &&
      (await track.canDecode().catch(() => false))
    ) {
      const samples = decodedSamples(track, signal);
      let held = null;
      let index = 0,
        output = 0,
        origin,
        canvas;
      const count = Math.round(duration * 30);
      try {
        for await (const sample of samples) {
          origin ??= sample.timestamp;
          const time = sample.timestamp - origin;
          if (held) {
            const end = Math.max(output, Math.min(count, Math.ceil((held.time + time) * 15 - 1e-7)));
            const packet = {bitmap: held.bitmap, repetitions: end - output, index: index++};
            held = null;
            try {
              yield packet;
            } finally {
              packet.bitmap.close();
            }
            output = end;
          }
          if (!canvas || canvas.width !== sample.displayWidth || canvas.height !== sample.displayHeight)
            canvas = new OffscreenCanvas(sample.displayWidth, sample.displayHeight);
          sample.draw(canvas.getContext('2d'), 0, 0, canvas.width, canvas.height);
          held = {time, bitmap: canvas.transferToImageBitmap()};
        }
        if (held) yield {bitmap: held.bitmap, repetitions: count - output, index};
        if (!held) throw Error('The video contains no decodable frames.');
      } catch (error) {
        signal.throwIfAborted();
        throw new VideoReadError(error.message, {cause: error});
      } finally {
        held?.bitmap.close();
      }
      return;
    }
    if (track) {
      const stats = await track.computePacketStats(120).catch(() => null);
      if (Number.isFinite(stats?.averagePacketRate) && stats.averagePacketRate > 0)
        rate = stats.averagePacketRate;
    }
  } finally {
    input.dispose();
  }
  const count = Math.round(duration * 30),
    native = Math.max(1, Math.round(duration * rate));
  let output = 0;
  for (let index = 0; index < native; index++) {
    signal.throwIfAborted();
    const time = Math.min(index / rate, duration - 0.0001);
    // Seek even to the current time when no frame is decoded yet (iOS loads only metadata).
    if (Math.abs(video.currentTime - time) > 0.0001 || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA)
      await waitForMedia(video, 'seeked', signal, () => {
        video.currentTime = time;
      });
    const end = index === native - 1 ? count : Math.min(count, Math.ceil(((index + 0.5) * 30) / rate - 1e-7));
    const bitmap = await createImageBitmap(video);
    try {
      yield {index, bitmap, repetitions: end - output};
    } finally {
      bitmap.close();
    }
    output = end;
  }
}
