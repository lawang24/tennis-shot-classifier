import manifest from '../../../model/stroke_gru/browser-assets/manifest.json' with {type: 'json'};
import {fps, frames} from './window.js';

export const detectOptions = {
  threshold: manifest.threshold,
  minGap: manifest.minGap,
  before: 1.2,
  after: 0.9,
};
export const centerDelay = (frames / 2 - 1) / fps;
