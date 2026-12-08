import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from model.training.build_dataset import load_manifest
from model.training.holdout_isolation import verify_holdout_isolation


class HoldoutIsolationTest(unittest.TestCase):
    def setUp(self):
        self.reserved = {
            "split": "test", "split_group": "locked-match", "youtube_id": "locked-upload",
            "media": {"sha256": "1" * 64},
        }
        loader = patch(
            "model.training.locked_benchmark.load_benchmark",
            return_value={"sources": {"locked-source": self.reserved}},
        )
        loader.start()
        self.addCleanup(loader.stop)

    def test_each_identity_protects_the_whole_recording(self):
        independent = {
            "split_group": "new-match", "youtube_id": "new-upload", "media": {"sha256": "2" * 64},
        }
        for split in ("train", "validation"):
            for source_id, overrides in (
                ("locked-source", {}), ("new-source", {"id": "locked-source"}),
                ("new-source", {"split_group": "locked-match"}),
                ("new-source", {"youtube_id": "locked-upload"}),
                ("new-source", {"media": self.reserved["media"]}),
            ):
                with self.subTest(split=split, overrides=overrides):
                    source = dict(independent, split=split, **overrides)
                    with self.assertRaisesRegex(ValueError, "Locked test recording"):
                        verify_holdout_isolation({"sources": {source_id: source}, "splits": {}})
            verify_holdout_isolation({"sources": {
                "locked-source": self.reserved, "other": dict(independent, split=split),
            }, "splits": {}})

    def test_long_passage_holdout_blocks_renamed_source(self):
        source = {"split": "validation", "youtube_id": "6F4CRuK_ttc", "media": {}}
        with self.assertRaisesRegex(ValueError, "Locked test recording"):
            verify_holdout_isolation({"sources": {"recut": source}, "splits": {}})

    def test_evaluation_source_placed_in_a_training_partition_is_rejected(self):
        for partition in ({"source_ids": ["locked-source"]}, {"events": [{"source_id": "locked-source"}]}):
            with self.subTest(partition=partition), self.assertRaisesRegex(ValueError, "different split"):
                verify_holdout_isolation({
                    "sources": {"locked-source": self.reserved}, "splits": {"train": partition},
                })

    def test_default_training_loader_protects_event_tables_and_class_views(self):
        with TemporaryDirectory() as temp:
            table = Path(temp) / "dataset-manifests/example/manifest.json"
            table.parent.mkdir(parents=True)
            table.write_text(json.dumps({
                "schema_version": 1, "unit": "window", "classes": ["serve"],
                "sources": {"other-cut": dict(self.reserved, split="validation")},
                "splits": {"validation": {"source_ids": ["other-cut"], "events": [{
                    "source_id": "other-cut", "annotation_index": 0, "label": "serve", "origin": "ai",
                }]}},
            }))
            view = table.with_name("view.json")
            view.write_text(json.dumps({
                "schema_version": 4, "source_manifest": str(table.relative_to(temp)), "classes": ["serve"],
            }))
            for selection in (table, view):
                with self.subTest(selection=selection), self.assertRaisesRegex(ValueError, "Locked test"):
                    load_manifest(selection)
