# Sol stroke labeling

Use the [label-tennis-strokes workflow](../.agents/skills/label-tennis-strokes/SKILL.md) to screen footage and assign one Sol Medium pass per match. Check for duplicate recordings and overlapping footage against the existing catalog and dataset splits. Keep related recordings in the same split.

## Download and index recordings

From the repository root, pass a JSON list of sources with `id`, `youtube_id`, `title`, and `url`. The [pilot source list](../scripts/pilot-sources.json) is the default when `--sources` is omitted.

```sh
npm run collect:download -- --directory "datasets/recordings/<match>" --sources /path/to/sources.json
```

The downloader uses yt-dlp (or uvx), Node.js and FFmpeg/ffprobe. It writes the video and download metadata under the match’s `media/` directory. The adjacent `manifest.json` records each recording’s SHA-256, URL, duration, frame rate and dimensions. Use the same command with `--index-only` to index existing downloads. A changed hash for a previously indexed source raises an error.

## Stroke definitions

Check the bounce, hitter, and racket–ball contact on the original footage. Mark a forehand or backhand when the near player hits a groundstroke after the bounce. Mark a serve for the delivery that opens a point. Skip volleys, rally overheads and far-player hits. Leave inconclusive actions unresolved. For a fully reviewed window with no near-player stroke, record `no_shot`.

Use seconds on the original recording’s timeline. Mark the first frame after the near player finishes the follow-through. A separately loaded excerpt starts at zero on its own timeline. Follow the [dataset instructions](../datasets/AGENTS.md) for timestamp placement and whole-recording joint tracking checks.

## Save a pass

Save the marks in `datasets/annotations/ai/<match>/labels.json`, or `passes/<pass-id>/labels.json` for a later pass. Record the source identity, recording hash, and pass path in the match’s `metadata.json`. Keep the AI origin, covered intervals, and unresolved events with the pass. Select eligible rows directly from a completed pass when building a dataset version. [Training guide](../model/training/README.md#from-ai-labels-to-a-dataset)
