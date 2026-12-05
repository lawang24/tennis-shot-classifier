"""Count the labels and source videos in a local dataset inventory."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.training.build_dataset import dataset_root, resolve_class_view, resolve_sources


def read_input(root, relative_path, *, optional=False):
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Inventory input leaves {root}: {path}")
    reference = {"path": str(relative_path)}
    try:
        body = path.read_bytes()
    except FileNotFoundError:
        if not optional:
            raise
        return None, {**reference, "status": "missing"}
    return json.loads(body), {**reference, "sha256": sha256(body).hexdigest()}


def shot_counts(events):
    return {
        "shot_events": len(events),
        "by_label": dict(Counter(event["label"] for event in events)),
        "by_origin": dict(Counter(event["origin"] for event in events)),
    }


def classifier_inventory(manifest, root):
    sources = manifest["sources"]
    events_by_source = defaultdict(list)
    all_events = []
    splits = {}
    for name, split in manifest["splits"].items():
        events = split["events"]
        all_events.extend(events)
        for event in events:
            events_by_source[event["source_id"]].append(event)
        video_files = {sources[source_id]["media"]["path"] for source_id in split["source_ids"]}
        splits[name] = {
            "video_files": len(video_files),
            **shot_counts(events),
        }

    videos = []
    for source_id, source in sources.items():
        media_path = source["media"]["path"]
        videos.append({
            "source_id": source_id,
            "title": source["title"],
            "split": source["split"],
            "media_path": media_path,
            "local_file_present": (root / media_path).is_file(),
            **shot_counts(events_by_source[source_id]),
        })
    return {
        "classes": manifest["classes"],
        "listed_video_files": len({video["media_path"] for video in videos}),
        "local_video_files": len({video["media_path"] for video in videos if video["local_file_present"]}),
        "labeled_video_files": len({video["media_path"] for video in videos if video["shot_events"]}),
        **shot_counts(all_events),
        "splits": splits,
        "videos": videos,
    }


def match_catalog(root):
    directory = Path("annotations/ai")
    if not (root / directory).is_dir():
        return None, {"path": str(directory), "status": "missing"}
    counts = Counter()
    passes = 0
    matches = sorted(p for p in (root / directory).glob("*/metadata.json") if not p.parent.is_symlink())
    for path in matches:
        metadata, _ = read_input(root, path.relative_to(root))
        for run in metadata["passes"]:
            labels = path.parent / run["labels"]
            if not labels.resolve().is_relative_to(path.parent):
                raise ValueError(f"Label path leaves match directory: {labels}")
            draft, _ = read_input(root, labels.relative_to(root))
            counts.update(row["label"] for row in draft["annotations"])
            passes += 1
    return {
        "current_draft_mark_count": sum(counts.values()), "by_label": dict(counts),
        "matches": len(matches), "passes": passes,
    }, {"path": str(directory)}


def build_inventory(manifest_path):
    manifest_path = manifest_path.resolve()
    root = dataset_root(manifest_path)
    manifest, manifest_ref = read_input(root, manifest_path.relative_to(root))
    if manifest["schema_version"] in (2, 3, 4) or (
        manifest["schema_version"] == 1 and manifest_path.parent.parent.name == "dataset-manifests"
    ):
        if manifest["schema_version"] in (2, 3):
            manifest = resolve_sources(manifest, root, verify_media=False)
        elif manifest["schema_version"] == 4:
            manifest = resolve_class_view(manifest, root, verify_media=False)
            manifest_ref["source_manifest"] = {
                "path": manifest["source_manifest"], "sha256": manifest["source_manifest_sha256"],
            }
        catalog, catalog_ref = match_catalog(root)
    elif manifest["schema_version"] == 1:
        catalog, catalog_ref = read_input(root, "ai/catalog.json", optional=True)
    else:
        raise ValueError(f"Unknown manifest schema in {manifest_path}")
    inventory = {
        "dataset_id": manifest["dataset_id"],
        "inputs": {"classifier_manifest": manifest_ref, "ai_catalog": catalog_ref},
        "classifier": classifier_inventory(manifest, root),
        "ai_catalog": None,
    }
    if catalog is not None:
        inventory["ai_catalog"] = {"current_draft_marks": catalog["current_draft_mark_count"]}
        if "matches" in catalog:
            inventory["ai_catalog"].update(matches=catalog["matches"], passes=catalog["passes"],
                                           by_label=catalog["by_label"])
    return inventory


def print_table(headers, rows):
    values = [headers, *(tuple(map(str, row)) for row in rows)]
    widths = [max(map(len, column)) for column in zip(*values)]
    for row in values:
        print("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())


def shot_columns(summary, classes):
    origins = ", ".join(
        f"{count} {'AI' if origin == 'ai' else origin}"
        for origin, count in sorted(summary["by_origin"].items())
    )
    return (
        *(summary["by_label"].get(label, 0) for label in classes),
        summary["shot_events"],
        origins or "—",
    )


def print_inventory(inventory):
    classifier = inventory["classifier"]
    classes = classifier["classes"]
    class_headers = tuple(label.capitalize() for label in classes)
    shot_headers = (*class_headers, "Total", "Label origin")
    unit = "labeled windows" if "no_shot" in classes else "shot labels"
    print(f"{inventory['dataset_id']} · {classifier['shot_events']} {unit} across "
          f"{classifier['labeled_video_files']} labeled videos")
    print(f"{classifier['local_video_files']} of {classifier['listed_video_files']} listed video files are available locally\n")
    splits = classifier["splits"]
    split_rows = [
        (name.capitalize(), split["video_files"], *shot_columns(split, classes))
        for name, split in splits.items()
    ]
    split_rows.append(("Total", classifier["labeled_video_files"], *shot_columns(classifier, classes)))
    print_table(("Split", "Videos", *shot_headers), split_rows)

    videos = classifier["videos"]
    print("\nClassifier labels by video")
    print_table(("Split", "Video", *shot_headers), (
        (name.capitalize(), video["title"], *shot_columns(video, classes))
        for name in splits for video in videos if video["split"] == name
    ))

    catalog = inventory["ai_catalog"]
    if catalog is not None:
        print(f"AI catalog · {catalog['current_draft_marks']} current draft marks, including alternate passes")
    for reference in inventory["inputs"].values():
        if reference.get("status") == "missing":
            print(f"Unavailable inventory input {reference['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Classifier manifest in a version directory under datasets/")
    manifest_path = parser.parse_args().manifest.resolve()
    try:
        inventory = build_inventory(manifest_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print_inventory(inventory)


if __name__ == "__main__":
    main()
