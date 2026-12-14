"""Run a research checkpoint on a video. The released model uses the `tennis-shot-classifier` command."""
import argparse
import json
from pathlib import Path

from demo.pipeline.stroke_gru import recognize_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m demo.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Print shot predictions as JSON.")
    predict.add_argument("video", type=Path)
    predict.add_argument("--checkpoint", type=Path, required=True, help="Trained stroke GRU .pt checkpoint.")
    predict.add_argument("--trackers", type=Path, required=True, help="Stroke GRU tracker code and weights directory.")
    predict.add_argument("--mirrored", action="store_true", help="The source video is horizontally mirrored.")
    predict.add_argument("--limit", type=float, help="Analyze only the first N seconds.")
    predict.add_argument("--threshold", type=float, default=.98, help="Minimum stroke probability (default %(default)s).")
    predict.add_argument("--min-gap", type=float, default=2.0, help="Minimum seconds between events (default %(default)s).")
    args = parser.parse_args(argv)
    try:
        result = recognize_checkpoint(args.video, args.checkpoint, args.trackers, mirrored=args.mirrored,
                                      limit=args.limit, threshold=args.threshold, min_gap=args.min_gap)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"{parser.prog}: Run research checkpoints in the tracker environment described in the README ({exc})\n")
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
