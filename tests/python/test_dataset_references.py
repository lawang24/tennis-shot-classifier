import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from model.training.build_dataset import ARCHIVED_HUMAN_LABELS, REVIEW_ARCHIVE, load_manifest, selected_rows
from model.training.dataset_inventory import build_inventory

from tests.python.benchmark_fixture import use_synthetic_benchmark


class DatasetReferencesTest(unittest.TestCase):
    def setUp(self):
        use_synthetic_benchmark(self)

    def test_positive_view_follows_reviewed_labels_and_preserves_event_ids(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            reviewed = root / "dataset-manifests/reviewed/manifest.json"
            view = root / "dataset-manifests/v4/consolidated-manifest.json"
            reviewed.parent.mkdir(parents=True)
            view.parent.mkdir(parents=True)
            positives = ["forehand", "backhand", "serve"]
            classes = [*positives, "no_shot"]
            sources = {}
            splits = {}
            for name in ("train", "validation", "test"):
                indices = [2, 4, 8, 13]
                sources[name] = {
                    "id": name, "title": name, "split": name, "split_group": name,
                    "media": {"path": f"{name}.mp4"}, "selected_annotation_indices": indices,
                }
                events = [
                    {"source_id": name, "annotation_index": index, "timestamp_seconds": index + 0.25,
                     "label": label, "origin": "ai", "timing_verified": True}
                    for index, label in zip(indices, ["forehand", "no_shot", "backhand", "serve"])
                ]
                splits[name] = {
                    "source_ids": [name], "events": events, "class_counts": dict.fromkeys(classes, 1),
                    "label_origin_counts": {"ai": 4},
                }
            sources["background"] = {
                "id": "background", "title": "Background", "split": "train", "split_group": "background",
                "media": {"path": "background.mp4"}, "selected_annotation_indices": [7],
            }
            train = splits["train"]
            train["events"][0].update(start_seconds=1.25, end_seconds=3.25)
            train["source_ids"].append("background")
            train["events"].append({
                "source_id": "background", "annotation_index": 7, "timestamp_seconds": 7.5,
                "label": "no_shot", "origin": "human", "timing_verified": False,
            })
            train["class_counts"]["no_shot"] += 1
            train["label_origin_counts"]["human"] = 1
            sources["holdout"] = {
                "id": "holdout", "title": "Holdout", "split": "regression", "split_group": "holdout",
                "media": {"path": "regression.mp4"},
            }
            authority = {
                "schema_version": 1, "dataset_id": "reviewed", "unit": "two-second near-player window",
                "sources": sources, "splits": splits, "classes": classes,
            }
            reviewed.write_text(json.dumps(authority))
            view.write_text(json.dumps({
                "schema_version": 4, "dataset_id": "v4-positives", "classes": positives,
                "source_manifest": "dataset-manifests/reviewed/manifest.json",
            }))

            resolved = load_manifest(view)
            self.assertEqual(resolved["source_manifest_sha256"], sha256(reviewed.read_bytes()).hexdigest())
            self.assertEqual(resolved["dataset_id"], "v4-positives")
            self.assertEqual(resolved["classes"], positives)
            self.assertEqual(resolved["sources"]["holdout"], sources["holdout"])
            self.assertEqual(resolved["sources"]["background"]["selected_annotation_indices"], [])
            for name, split in resolved["splits"].items():
                self.assertEqual(split["source_ids"], [name])
                expected = [event for event in splits[name]["events"] if event["label"] in positives]
                self.assertEqual(split["events"], expected)
                self.assertEqual(resolved["sources"][name]["selected_annotation_indices"], [2, 8, 13])
                self.assertEqual(split["class_counts"], dict.fromkeys(positives, 1))
                self.assertEqual(split["label_origin_counts"], {"ai": 3})
            inventory = build_inventory(view)
            self.assertEqual(inventory["inputs"]["classifier_manifest"]["source_manifest"], {
                "path": str(reviewed.relative_to(root)), "sha256": resolved["source_manifest_sha256"],
            })
            self.assertEqual(inventory["classifier"]["shot_events"], 9)
            self.assertEqual(inventory["classifier"]["by_label"], dict.fromkeys(positives, 3))
            self.assertEqual(inventory["classifier"]["splits"]["train"]["video_files"], 1)
            self.assertEqual(set(inventory["inputs"]), {"classifier_manifest", "ai_catalog"})

            train["events"][-1]["label"] = "backhand"
            train["class_counts"].update(no_shot=1, backhand=2)
            reviewed.write_text(json.dumps(authority))
            updated = load_manifest(view)
            self.assertEqual(updated["source_manifest_sha256"], sha256(reviewed.read_bytes()).hexdigest())
            self.assertNotEqual(updated["source_manifest_sha256"], resolved["source_manifest_sha256"])
            self.assertEqual(updated["splits"]["train"]["events"][-1], train["events"][-1])
            self.assertEqual(updated["sources"]["background"]["selected_annotation_indices"], [7])
            self.assertIn("background", updated["splits"]["train"]["source_ids"])
            self.assertEqual(build_inventory(view)["classifier"]["by_origin"], {"ai": 9, "human": 1})

    def test_subset_keeps_clip_ids_and_pins_original_rows(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            version = root / "dataset-manifests/v2"
            version.mkdir(parents=True)
            sources = {}
            for split in ("train", "validation", "test"):
                path = root / "annotations/ai" / split / "labels.json"
                path.parent.mkdir(parents=True)
                rows = [
                    {"timestamp": i, "label": label} for i, label in
                    enumerate(["forehand", "no_shot", "backhand", "serve"])
                ]
                path.write_text(json.dumps({"annotations": rows}))
                sources[split] = {
                    "split": split, "split_group": split,
                    "media": {"path": f"{split}.mp4", "sha256": split, "duration_seconds": 4},
                    "labels": {
                        "path": str(path.relative_to(root)),
                        "sha256": sha256(path.read_bytes()).hexdigest(),
                        "origin": "ai", "indices": [0, 2, 3],
                    },
                }
            manifest = version / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 2, "dataset_id": "fixture", "sources": sources,
            }))
            events = load_manifest(manifest)["splits"]["test"]["events"]
            self.assertEqual([e["annotation_index"] for e in events], [0, 1, 2])
            self.assertEqual([e["timestamp_seconds"] for e in events], [0, 2, 3])
            selection = json.loads(manifest.read_text())
            selection["schema_version"] = 3
            for source in selection["sources"].values():
                source["selected_annotation_indices"] = [0, 1, 2]
            train = selection["sources"]["train"]
            selection["sources"]["partial"] = dict(train, selected_annotation_indices=[1])
            selection["sources"]["excluded"] = dict(train, selected_annotation_indices=[])
            working = version / "working.json"
            working.write_text(json.dumps(selection))
            resolved = load_manifest(working)
            self.assertIn("excluded", resolved["sources"])
            train_split = resolved["splits"]["train"]
            self.assertEqual(train_split["source_ids"], ["train", "partial"])
            retained = [e for e in train_split["events"] if e["source_id"] == "partial"]
            self.assertEqual([(e["annotation_index"], e["timestamp_seconds"]) for e in retained], [(1, 2)])
            for invalid in ([1, 1], [3], [1, 0], [True]):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "clip"):
                    selection["sources"]["partial"]["selected_annotation_indices"] = invalid
                    working.write_text(json.dumps(selection))
                    load_manifest(working)
            path.write_text(json.dumps({"annotations": rows[::-1]}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_manifest(manifest)

    def test_full_verification_ignores_retired_benchmark_and_checks_pinned_human_labels(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "checkout/datasets"
            version = root / "dataset-manifests/example"
            version.mkdir(parents=True)
            archived = Path(temp) / REVIEW_ARCHIVE / "datasets" / ARCHIVED_HUMAN_LABELS
            archived.parent.mkdir(parents=True)
            archived.write_text('{"annotations": []}')
            video = root / "match.mp4"
            video.write_bytes(b"match")
            source = {
                "id": "match", "split": "test", "split_group": "match",
                "media": {"path": video.name, "sha256": sha256(video.read_bytes()).hexdigest()},
                "labels": {"path": str(ARCHIVED_HUMAN_LABELS), "sha256": sha256(archived.read_bytes()).hexdigest()},
            }
            holdout = {
                "id": "old", "split": "regression", "split_group": "old",
                "media": {"path": "absent.mp4", "sha256": "1" * 64},
            }
            manifest = version / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "sources": {"match": source, "old": holdout}, "splits": {},
                "regression": {"path": "absent.json"},
            }))
            load_manifest(manifest, verify_media=True)
            archived.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_manifest(manifest, verify_media=True)

    def test_selection_rejects_invalid_membership(self):
        for indices in ([], [-1], [2], [0, 0], [1, 0], [False], [0.5]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                selected_rows(["first", "second"], {"indices": indices, "path": "labels.json"})

    def test_unfiltered_file_retains_source_row_indices(self):
        rows = [{"source_id": "a"}, {"source_id": "b"}]
        self.assertEqual(list(selected_rows(rows, {})), list(enumerate(rows)))

