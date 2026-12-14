"""Private inference code. Training and the demo import it; applications should use the public API."""
import json
from pathlib import Path

SPEC_PATH = Path(__file__).with_name("spec.json")
SPEC = json.loads(SPEC_PATH.read_text())
FRAMES = SPEC["frames"]
JOINT_CHANNELS = len(SPEC["joints"]) * len(SPEC["joint_channels"])
CHANNELS = JOINT_CHANNELS + len(SPEC["object_channels"])
