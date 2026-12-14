"""Save a short clip of every shot: python examples/highlights.py match.mp4 clips/

Clips have no sound. The analysis is saved beside them, so a second run skips the slow part.
"""
import argparse
from pathlib import Path

import cv2

from tennis_shot_classifier import Analysis, analyze


def cut(video, shot, path):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.set(cv2.CAP_PROP_POS_FRAMES, round(shot.start * fps))
        writer = None
        for _ in range(round((shot.end - shot.start) * fps)):
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            writer.write(frame)
        if writer is not None:
            writer.release()
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stroke", help="Keep only this stroke, such as forehand")
    parser.add_argument("--threshold", type=float, help="Lower this to find more shots")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    saved = args.output / f"{args.video.name}.analysis.json"
    if saved.exists():
        result = Analysis.load(saved)
    else:
        result = analyze(args.video, on_progress=lambda done: print(f"\rAnalyzing {done:.0%}", end="", flush=True))
        print()
        result.save(saved)
    for shot in result.find_shots(threshold=args.threshold):
        if args.stroke in (None, shot.stroke):
            path = args.output / f"{shot.time:08.2f}-{shot.stroke}.mp4"
            cut(args.video, shot, path)
            print(path)


if __name__ == "__main__":
    main()
