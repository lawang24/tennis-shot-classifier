import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from demo.cli import main
from demo.pipeline import recognize_video
from model.stroke_gru.release import ASSET_DIR, MANIFEST


class CliTests(unittest.TestCase):
    def test_plain_predict_uses_the_browser_release_and_its_decoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "match.mp4"
            cap = Mock()
            cap.get.side_effect = {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 300}.get
            with patch.dict(os.environ, {"TENNIS_SHOT_CLASSIFIER_MODEL_DIR": "", "TENNIS_RECOGNITION_MODEL_DIR": ""}), \
                 patch("demo.pipeline.cv2.VideoCapture", return_value=cap), \
                 patch("demo.pipeline.recognize_release", return_value={"events": []}) as run, \
                 contextlib.redirect_stdout(io.StringIO()) as stdout:
                main(["predict", str(source), "--limit", "4", "--mirrored"])
            self.assertEqual(json.loads(stdout.getvalue()), {"events": []})
            run.assert_called_once_with(source.resolve(), ASSET_DIR, 30, 300, 4, True,
                                        MANIFEST["threshold"], MANIFEST["minGap"])
            cap.release.assert_called_once()

    def test_checkpoint_overrides_preserve_their_decoder_and_allow_explicit_settings(self):
        cap = Mock()
        cap.get.side_effect = {cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 300}.get
        with patch("demo.pipeline.cv2.VideoCapture", return_value=cap), patch("demo.pipeline.recognize_checkpoint") as run:
            recognize_video("match.mp4", checkpoint="custom.pt", trackers="trackers")
            self.assertEqual(run.call_args.args[-2:], (.98, 2))
            recognize_video("match.mp4", checkpoint="custom.pt", trackers="trackers", threshold=.7, min_gap=1)
            self.assertEqual(run.call_args.args[-2:], (.7, 1))
        with self.assertRaisesRegex(ValueError, "Supply both"):
            recognize_video("match.mp4", checkpoint="custom.pt")

    def test_packaged_release_runs_on_video_without_a_player(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "empty-court.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 1, (64, 64))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(2):
                    writer.write(np.zeros((64, 64, 3), np.uint8))
            finally:
                writer.release()
            result = recognize_video(source, model_dir=ASSET_DIR)
        self.assertEqual(result["model"], MANIFEST["model"])
        self.assertEqual(result["checkpoint"], MANIFEST["checkpoint_sha256"])
        self.assertEqual(result["classes"], MANIFEST["classes"])
        self.assertEqual(result["duration"], 2)
        self.assertEqual(result["classifiedWindows"], 0)
        self.assertEqual(result["events"], [])

    def test_setup_reports_corrupt_release_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = next(iter(MANIFEST["assets"]))
            (Path(tmp) / name).write_bytes(b"corrupt")
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                main(["setup", "--model-dir", tmp])
            self.assertIn(name, stderr.getvalue())
            self.assertIn("checksum mismatch", stderr.getvalue())
