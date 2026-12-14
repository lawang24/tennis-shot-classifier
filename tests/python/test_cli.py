import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from demo.cli import main as research_main
from tennis_shot_classifier._inference.release import MANIFEST
from tennis_shot_classifier.cli import main
from tests.python.test_api import example_analysis


def run(arguments, entry=main):
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
        entry(arguments)
    return json.loads(stdout.getvalue())


class CliTests(unittest.TestCase):
    def test_predict_prints_the_release_report(self):
        analysis = example_analysis()
        with patch("tennis_shot_classifier.cli.analyze", return_value=analysis) as analyze:
            report = run(["predict", "match.mp4", "--limit", "4", "--mirrored"])
        analyze.assert_called_once_with(Path("match.mp4"), model_dir=None, mirrored=True, limit=4)
        self.assertEqual(list(report), ["source", "model", "checkpoint", "classes", "runtime", "duration",
                                        "classifiedWindows", "events"])
        self.assertEqual(report["classes"], MANIFEST["classes"])
        self.assertEqual(report["classifiedWindows"], 5)
        self.assertEqual(report["events"], [
            {"id": 1, "time": 2.0, "start": 0.8, "end": 2.9, "stroke": "forehand", "score": 0.98}])

    def test_predict_applies_detection_settings_and_saves_the_analysis(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch("tennis_shot_classifier.cli.analyze", return_value=example_analysis()):
            path = Path(tmp) / "match.json"
            report = run(["predict", "match.mp4", "--threshold", ".5", "--min-gap", "1", "--save", str(path)])
            self.assertTrue(path.exists())
        self.assertEqual([event["stroke"] for event in report["events"]], ["forehand", "serve"])

    def test_bad_detection_settings_fail_before_analysis(self):
        for option, value in (("--threshold", "0"), ("--threshold", "nan"), ("--min-gap", "-1"), ("--min-gap", "nan")):
            with self.subTest(option=option, value=value), patch("tennis_shot_classifier.cli.analyze") as analyze, \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["predict", "match.mp4", option + "=" + value])
            analyze.assert_not_called()

    def test_setup_reports_corrupt_release_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = next(iter(MANIFEST["assets"]))
            (Path(tmp) / name).write_bytes(b"corrupt")
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                main(["setup", "--model-dir", tmp])
            self.assertIn(name, stderr.getvalue())
            self.assertIn("checksum mismatch", stderr.getvalue())

    def test_research_checkpoints_keep_their_decoder_and_allow_explicit_settings(self):
        command = ["predict", "match.mp4", "--checkpoint", "custom.pt", "--trackers", "trackers"]
        with patch("demo.cli.recognize_checkpoint", return_value={"events": []}) as recognize:
            run(command, research_main)
            self.assertEqual((recognize.call_args.kwargs["threshold"], recognize.call_args.kwargs["min_gap"]), (.98, 2))
            run(command + ["--threshold", ".7", "--min-gap", "1"], research_main)
            self.assertEqual((recognize.call_args.kwargs["threshold"], recognize.call_args.kwargs["min_gap"]), (.7, 1))
