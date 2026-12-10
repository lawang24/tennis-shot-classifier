"""Resolve pinned shot labels from match files or build a legacy manifest."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.training.holdout_isolation import verify_holdout_isolation


SPLITS = ("train", "validation", "test")
SHOT_CLASSES = ("forehand", "backhand", "serve")
# Forehand, backhand and serve rows of the selection the release was trained on.
DEFAULT_MANIFEST = Path("datasets/dataset-manifests/stroke-only-view-2026-12-02/manifest.json")


# Older classifier selections pin this human label file at its original path.
REVIEW_ARCHIVE = Path("tennis-shot-recognition-local-archive/2026-11-30-retired-labels")
ARCHIVED_HUMAN_LABELS = Path("annotations/human/snapshots/annotations-r101.json")


def file_sha256(path):
    digest = sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def exclusive_json(path, value):
    # Publish a complete manifest without overwriting an existing version.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.pending-', delete=False) as file:
            temporary = file.name
            json.dump(value, file, allow_nan=False)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def dataset_root(path):
    version = path.resolve().parent
    if version.parent.name == "dataset-manifests":
        return version.parent.parent
    return version.parent  # Original, single-level version directories.


def dataset_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Dataset path leaves {root}: {path}")
    return path


def pinned_input_path(root, name):
    path = dataset_path(root, name)
    relative = path.relative_to(root)
    if root.name == "datasets" and relative == ARCHIVED_HUMAN_LABELS and not path.exists():
        archive = root.parent.parent / REVIEW_ARCHIVE / "datasets"
        return dataset_path(archive, relative)
    return path


def manifest_hashes(path, manifest):
    hashes = {"manifest_sha256": file_sha256(path)}
    if "source_manifest_sha256" in manifest:
        hashes["source_manifest_sha256"] = manifest["source_manifest_sha256"]
    return hashes


def selected_rows(rows, labels):
    """Indices in a projected label file retain the existing v2 clip IDs."""
    if "indices" not in labels:
        return enumerate(rows)
    indices = labels["indices"]
    if (
        not isinstance(indices, list) or not indices
        or any(type(i) is not int or not 0 <= i < len(rows) for i in indices)
        or indices != sorted(set(indices))
    ):
        raise ValueError(f"Invalid annotation indices in {labels['path']}")
    return enumerate(rows[i] for i in indices)


def resolve_sources(recipe, root, *, verify_media, recipe_sha256=None):
    checked_files = {}
    annotation_files = {}
    group_splits = {}
    media_splits = {}
    sources = {}
    splits = {name: {"source_ids": [], "events": []} for name in SPLITS}

    def checked_path(record, *, verify=True):
        path = pinned_input_path(root, record["path"])
        if not verify:
            return path
        if path not in checked_files:
            checked_files[path] = file_sha256(path)
        if checked_files[path] != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        return path

    records = recipe["sources"]
    if isinstance(records, dict):
        records = (dict(record, id=source_id) for source_id, record in records.items())
    for source in records:
        source_id = source["id"]
        split = source["split"]
        group = source["split_group"]
        media = source["media"]
        if source_id in sources or split not in (*SPLITS, "regression"):
            raise ValueError(f"Invalid source or split: {source_id} ({split})")
        if group_splits.setdefault(group, split) != split:
            raise ValueError(f"Source group crosses splits: {group}")
        if media_splits.setdefault(media["sha256"], split) != split:
            raise ValueError(f"Identical media crosses splits: {source_id}")
        sources[source_id] = source

        if split == "regression":
            continue

        checked_path(media, verify=verify_media)
        labels = source["labels"]
        origin = labels["origin"]
        if origin not in ("ai", "human"):
            raise ValueError(f"Unknown label origin: {origin}")
        path = checked_path(labels, verify=False)
        if path not in annotation_files:
            contents = path.read_bytes()
            annotation_files[path] = sha256(contents).hexdigest(), json.loads(contents)
        digest, draft = annotation_files[path]
        if digest != labels["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        if (draft.get("source_id", source_id) != source_id
                or draft.get("source_sha256", media["sha256"]) != media["sha256"]):
            raise ValueError(f"Annotation source mismatch for {source_id}: {path}")
        seen = set()
        source_events = []
        for index, row in selected_rows(draft["annotations"], labels):
            if row.get("source_id", source_id) != source_id:
                if "indices" in labels:
                    raise ValueError(f"Selected annotation belongs to another source: {source_id}")
                continue
            label = row["label"]
            timestamp = row["timestamp"]
            human_labeled = row.get("human_labeled", False)
            if (
                label not in SHOT_CLASSES
                or row.get("target", "near") != "near"
                or human_labeled != (origin == "human")
                or type(timestamp) not in (int, float)
                or not math.isfinite(timestamp)
                or not 0 <= timestamp <= media["duration_seconds"]
                or (timestamp, label) in seen
            ):
                raise ValueError(f"Invalid or duplicate shot: {path}, annotation {index}")
            seen.add((timestamp, label))
            timing_verified = row.get("timing_verified", False)
            source_events.append({
                "source_id": source_id,
                "annotation_index": index,
                "timestamp_seconds": timestamp,
                "label": label,
                "origin": origin,
                "timing_verified": timing_verified,
            })
        if not seen:
            raise ValueError(f"No shot labels for {source_id} in {path}")
        if recipe.get("schema_version") == 3:
            # Apply visibility review after v2 has assigned the original clip IDs.
            indices = source["selected_annotation_indices"]
            if not isinstance(indices, list) or any(type(i) is not int for i in indices):
                raise ValueError(f"Invalid clip selection for {source_id}")
            keep = set(indices)
            source_events = [e for e in source_events if e["annotation_index"] in keep]
            if indices != sorted(keep) or len(source_events) != len(indices):
                raise ValueError(f"Duplicate, unordered or unknown clip indices for {source_id}")
        if source_events:
            splits[split]["source_ids"].append(source_id)
            splits[split]["events"].extend(source_events)

    for name, split in splits.items():
        labels = Counter(event["label"] for event in split["events"])
        if set(labels) != set(SHOT_CLASSES):
            raise ValueError(f"Missing shot classes in {name}")
        split["class_counts"] = dict(labels)
        split["label_origin_counts"] = dict(Counter(event["origin"] for event in split["events"]))

    return {
        "schema_version": recipe.get("schema_version", 1),
        "dataset_id": recipe["dataset_id"],
        "unit": "near-player shot event",
        "classes": list(SHOT_CLASSES),
        **({"recipe_sha256": recipe_sha256} if recipe_sha256 else {}),
        "sources": sources,
        "splits": splits,
        **({"regression": recipe["regression"]} if "regression" in recipe else {}),
    }


def build_manifest(recipe_file, dataset_root):
    recipe = json.loads(recipe_file.read_bytes())
    manifest = resolve_sources(recipe, dataset_root, verify_media=True, recipe_sha256=file_sha256(recipe_file))
    verify_holdout_isolation(manifest)
    return manifest


def verify_event_table(manifest, path, root):
    """Check the pinned files and split isolation of a materialized selection."""
    def verify(name, digest):
        target = pinned_input_path(root, name)
        if file_sha256(target) != digest:
            raise ValueError(f"SHA-256 mismatch: {target}")
        return target

    groups, media = {}, {}
    for source in manifest["sources"].values():
        split = source["split"]
        if (groups.setdefault(source["split_group"], split) != split
                or media.setdefault(source["media"]["sha256"], split) != split):
            raise ValueError(f"Source group or identical media crosses splits: {source['id']}")
        if split == "regression":  # Historical source assignment, outside the classifier splits.
            continue
        for kind in ("media", "labels"):
            if kind in source:
                verify(source[kind]["path"], source[kind]["sha256"])
    for field in ("positive_parent_manifest", "no_shot_parent_manifest", "parent_manifest"):
        if field in manifest:
            verify(manifest[field], manifest[field + "_sha256"])
    for field in ("provenance", "exclusions", "negative_reviews"):
        if field in manifest:
            verify(path.parent / manifest[field], manifest[field + "_sha256"])
    for name, block in manifest["splits"].items():
        if any(manifest["sources"][event["source_id"]]["split"] != name for event in block["events"]):
            raise ValueError(f"Event belongs to a different split: {name}")


def resolve_class_view(view, root, *, verify_media):
    """Filter the authoritative event rows without renumbering clip IDs."""
    path = dataset_path(root, view["source_manifest"])
    body = path.read_bytes()
    source = json.loads(body)
    classes = view["classes"]
    if source["schema_version"] != 1 or "splits" not in source:
        raise ValueError(f"Class view requires a materialized event table: {path}")
    if not classes or len(set(classes)) != len(classes) or not set(classes) <= set(source["classes"]):
        raise ValueError(f"Invalid classes for {path}: {classes}")
    if verify_media:
        verify_event_table(source, path, root)
    splits = {}
    indices = defaultdict(list)
    for name, block in source["splits"].items():
        events = [event for event in block["events"] if event["label"] in classes]
        for event in events:
            indices[event["source_id"]].append(event["annotation_index"])
        splits[name] = {
            "source_ids": [sid for sid in block["source_ids"] if indices.get(sid)],
            "events": events,
            "class_counts": dict(Counter(e["label"] for e in events)),
            "label_origin_counts": dict(Counter(e["origin"] for e in events)),
        }
    sources = {
        sid: (record if record["split"] == "regression" else
              dict(record, selected_annotation_indices=sorted(indices[sid])))
        for sid, record in source["sources"].items()
    }
    return {
        **view, "source_manifest_sha256": sha256(body).hexdigest(), "unit": source["unit"],
        "sources": sources, "splits": splits,
        **({"regression": source["regression"]} if "regression" in source else {}),
    }


def load_manifest(path, *, verify_media=False):
    """Read either a legacy event table or a reference-only match selection."""
    path = path.resolve()
    manifest = json.loads(path.read_bytes())
    if manifest["schema_version"] == 1:
        if verify_media:
            verify_event_table(manifest, path, dataset_root(path))
    elif manifest["schema_version"] == 4:
        manifest = resolve_class_view(manifest, dataset_root(path), verify_media=verify_media)
    elif manifest["schema_version"] in (2, 3):
        manifest = resolve_sources(manifest, dataset_root(path), verify_media=verify_media)
    else:
        raise ValueError(f"Unknown manifest schema in {path}")
    verify_holdout_isolation(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="Reference manifest or legacy recipe under datasets/")
    args = parser.parse_args()
    recipe_file = args.recipe.resolve()
    destination = recipe_file.with_name("manifest.json")
    try:
        spec = json.loads(recipe_file.read_bytes())
        if (spec.get("schema_version") in (2, 3, 4)
                or ("splits" in spec and not recipe_file.with_name("recipe.json").exists())):
            manifest = load_manifest(recipe_file, verify_media=True)
        elif recipe_file == destination:
            # Rebuild the original manifest in memory against its pinned recipe.
            manifest = build_manifest(recipe_file.with_name("recipe.json"), dataset_root(recipe_file))
            if spec != manifest:
                raise ValueError(f"{recipe_file} differs from its recipe")
        elif "schema_version" in spec and spec["schema_version"] != 1:
            raise ValueError(f"Unknown manifest schema in {recipe_file}")
        else:
            manifest = build_manifest(recipe_file, dataset_root(recipe_file))
            try:
                exclusive_json(destination, manifest)
            except FileExistsError:
                if json.loads(destination.read_text()) != manifest:
                    raise ValueError(f"{destination} already exists with different content. Use a new version.")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    for name, split in manifest["splits"].items():
        print(f"{name}: {len(split['events'])} events {split['class_counts']}")


if __name__ == "__main__":
    main()
