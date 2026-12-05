"""Input dimensions and output class sets for the stroke GRU family."""
import json
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("spec.json").read_text())
FRAMES = SPEC["frames"]
JOINT_CHANNELS = len(SPEC["joints"]) * len(SPEC["joint_channels"])
CHANNELS = JOINT_CHANNELS + len(SPEC["object_channels"])
