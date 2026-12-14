"""Command-line access to the released model."""
import argparse
import json
from pathlib import Path

from ._inference.release import MANIFEST, verify_assets
from .analyzer import analyze


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tennis-shot-classifier", description="Classify tennis shots in a video.")
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Verify the bundled fused Stroke GRU and its trackers.")
    setup.add_argument("--model-dir", type=Path, help="Install or verify the released ONNX files in this directory.")
    predict = commands.add_parser("predict", help="Print shot predictions as JSON.")
    predict.add_argument("video", type=Path)
    predict.add_argument("--model-dir", type=Path, help="Directory containing a copy of the released ONNX files.")
    predict.add_argument("--mirrored", action="store_true", help="The source video is horizontally mirrored.")
    predict.add_argument("--limit", type=float, help="Analyze only the first N seconds.")
    predict.add_argument("--threshold", type=float, help=f"Minimum stroke probability (default {MANIFEST['threshold']}).")
    predict.add_argument("--min-gap", type=float, help=f"Minimum seconds between events (default {MANIFEST['minGap']}).")
    predict.add_argument("--save", type=Path, metavar="FILE",
                         help="Also save the full analysis, including tracking, for Analysis.load.")
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            directory = verify_assets(args.model_dir, install_missing=True)
            print(f"Verified {MANIFEST['model']} in {directory}")
            return
        check_settings(args.threshold, args.min_gap)
        result = analyze(args.video, model_dir=args.model_dir, mirrored=args.mirrored, limit=args.limit)
        if args.save:
            result.save(args.save)
        print(json.dumps(report(result, args.threshold, args.min_gap), indent=2))
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


def check_settings(threshold, min_gap):
    """Reject bad detection settings before the slow analysis."""
    if (threshold is not None and not 0 < threshold <= 1) or (min_gap is not None and not 0 < min_gap < float("inf")):
        raise ValueError("Choose a threshold in (0, 1] and a positive minimum gap")


def report(result, threshold=None, min_gap=None):
    shots = result.find_shots(threshold=threshold, min_gap=min_gap)
    return {
        "source": result.video.name, "model": result.model.name, "checkpoint": result.model.checkpoint,
        "classes": result.scores.classes, "runtime": "python", "duration": result.video.duration,
        "classifiedWindows": len(result.scores),
        "events": [{"id": index, **vars(shot)} for index, shot in enumerate(shots, 1)],
    }


if __name__ == "__main__":
    main()
