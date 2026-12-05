"""Command-line access to the pinned model."""

import argparse
import json
from pathlib import Path

from demo.events.events import DEFAULT_MIN_GAP, DEFAULT_THRESHOLD
from demo.pipeline import recognize_video
from model.tennis_rnn.assets import model_directory, setup_models


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recognize tennis shots in a video.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Download and verify the pinned model weights.")
    setup.add_argument("--model-dir", type=Path)
    predict = commands.add_parser("predict", help="Print recognition results as JSON.")
    predict.add_argument("video", type=Path)
    predict.add_argument("--model-dir", type=Path)
    predict.add_argument("--handedness", choices=["right", "left"], default="right")
    predict.add_argument("--mirrored", action="store_true", help="The source video is horizontally mirrored.")
    predict.add_argument("--limit", type=float, help="Analyze only the first N seconds.")
    predict.add_argument("--checkpoint", type=Path, help="Use a trained stroke GRU .pt checkpoint.")
    predict.add_argument("--trackers", type=Path, help="Stroke GRU tracker code and weights directory.")
    predict.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Minimum stroke probability (default .98).")
    predict.add_argument("--min-gap", type=float, default=DEFAULT_MIN_GAP, help="Minimum seconds between events (default 2).")
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            setup_models(model_directory(args.model_dir))
        else:
            result = recognize_video(
                args.video, model_dir=args.model_dir, handedness=args.handedness,
                mirrored=args.mirrored, limit=args.limit, checkpoint=args.checkpoint, trackers=args.trackers,
                threshold=args.threshold, min_gap=args.min_gap
            )
            print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
