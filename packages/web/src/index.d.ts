export type Stroke = 'forehand' | 'backhand' | 'serve';
export type Point = [x: number, y: number];

/** One stroke found in the video. Times are in seconds. */
export interface StrokeEvent {
  id: number;
  /** Center of the confident window run that produced the stroke. */
  time: number;
  stroke: Stroke;
  /** The winning class probability. */
  score: number;
  /** A playback interval around the stroke. */
  start: number;
  end: number;
}

/** One scored two-second window, timestamped at its center. */
export interface WindowSample {
  time: number;
  /** Probabilities in `model.classes` order: forehand, backhand, serve, no_shot. */
  scores: number[];
}

/** Tracking for one 30-per-second sample, in 1920x1080 frame coordinates. */
export interface PoseSample {
  time: number;
  /** 17 COCO keypoints flattened as x, y, confidence (51 numbers), or null when the near player was not tracked. */
  joints: number[] | null;
  /** Ball center, or null when no ball was found. */
  ball: Point | null;
  /** Racket head center, or null. `flow` marks a position filled by optical flow between detections. */
  racket: ({xy: Point; major?: number; minor?: number; angle?: number; flow?: boolean} & Record<string, unknown>) | null;
}

export interface AnalysisResult {
  /** The file name, when the input is a File. */
  source?: string;
  leftHanded: boolean;
  mirrored: boolean;
  model: string;
  checkpoint: string;
  classes: string[];
  /** Video duration analyzed, in seconds. */
  duration: number;
  classifiedWindows: number;
  samples: WindowSample[];
  poses: PoseSample[];
  events: StrokeEvent[];
}

export interface AnalysisProgress {
  message: string;
  /** 0 to 100. */
  percent: number;
  /** Live arrays that keep growing while the analysis runs. Copy them to keep a snapshot. */
  samples: WindowSample[];
  poses: PoseSample[];
  /** Seconds of video analyzed so far. */
  time: number;
  duration: number;
}

export interface RuntimeOptions {
  /** URL of the folder that `npx tennis-shot-classifier install-runtime` filled. It must be same-origin. */
  runtimeUrl: string | URL;
}

export interface AnalyzeOptions extends RuntimeOptions {
  /** Reflect the classifier input for a left-handed near player. Default false. */
  leftHanded?: boolean;
  /** The recording itself is horizontally flipped. Default false. */
  mirrored?: boolean;
  signal?: AbortSignal;
  onProgress?: (progress: AnalysisProgress) => void;
  /**
   * Called with each decoded frame and its time. The bitmap is transferred right after the
   * callback returns, so draw or copy it synchronously.
   */
  onFrame?: (bitmap: ImageBitmap, time: number) => void;
  /** Load fresh workers in the background after the run, so the next run starts at once. Default false. */
  keepWarm?: boolean;
}

export interface DetectOptions {
  threshold?: number;
  minGap?: number;
}

export declare const model: Readonly<{
  name: string;
  checkpoint: string;
  classes: readonly string[];
  threshold: number;
  minGap: number;
}>;

export declare function analyzeVideo(video: Blob, options: AnalyzeOptions): Promise<AnalysisResult>;
export declare function detectStrokes(samples: WindowSample[], duration: number, options?: DetectOptions): StrokeEvent[];
export declare function preloadRuntime(options: RuntimeOptions): void;
export declare function releaseRuntime(): void;
