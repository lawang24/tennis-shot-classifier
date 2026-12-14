"""Find and classify the near player's tennis strokes in video.

    from tennis_shot_classifier import analyze

    result = analyze("match.mp4")
    for shot in result.shots:
        print(shot.time, shot.stroke, shot.score)
"""
from .analyzer import Analyzer, analyze
from .results import JOINT_NAMES, Analysis, Frame, Joint, ModelInfo, Point, Racket, Scores, Shot, VideoInfo

__all__ = [
    "JOINT_NAMES", "Analysis", "Analyzer", "Frame", "Joint", "ModelInfo", "Point", "Racket",
    "Scores", "Shot", "VideoInfo", "analyze",
]
