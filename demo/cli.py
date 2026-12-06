"""Command-line access to the pinned model."""

import argparse
import json
from pathlib import Path

from demo.pipeline import recognize_video
from model.stroke_gru.release import MANIFEST, verify_assets


def main(argv=None):
    parser = argparse.ArgumentParser(description="Classify tennis shots in a video.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Verify the bundled fused Stroke GRU and its trackers.")
    setup.add_argument("--model-dir", type=Path, help="Install or verify the released ONNX files in this directory.")
    predict = commands.add_parser("predict", help="Print shot predictions as JSON.")
    predict.add_argument("video", type=Path)
    predict.add_argument("--model-dir", type=Path, help="Directory containing a copy of the released ONNX files.")
    predict.add_argument("--mirrored", action="store_true", help="The source video is horizontally mirrored.")
    predict.add_argument("--limit", type=float, help="Analyze only the first N seconds.")
    predict.add_argument("--checkpoint", type=Path, help="Use a trained stroke GRU .pt checkpoint.")
    predict.add_argument("--trackers", type=Path, help="Stroke GRU tracker code and weights directory.")
    predict.add_argument("--threshold", type=float, help=f"Minimum stroke probability (release default {MANIFEST['threshold']}).")
    predict.add_argument("--min-gap", type=float, help=f"Minimum seconds between events (release default {MANIFEST['minGap']}).")
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            directory = verify_assets(args.model_dir, install_missing=True)
            print(f"Verified {MANIFEST['model']} in {directory}")
        else:
            result = recognize_video(
                args.video, model_dir=args.model_dir,
                mirrored=args.mirrored, limit=args.limit, checkpoint=args.checkpoint, trackers=args.trackers,
                threshold=args.threshold, min_gap=args.min_gap
            )
            print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
