"""Print a Markdown inventory of local tennis labels and dataset selections."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from model.training.build_dataset import SPLITS, load_manifest
from model.training.dataset_inventory import classifier_inventory, read_input


INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError)


@dataclass
class LabelCollection:
    title: str
    location: str
    videos: dict
    files_by_video: dict


def repo_path(path):
    return f"`{path.relative_to(REPO).as_posix()}`"


def video_link(title, youtube_id):
    if youtube_id:
        return f"[{title}](https://www.youtube.com/watch?v={youtube_id})"
    return title


def ai_sources(root, issues):
    """Count every draft pass registered by each match."""
    ai = defaultdict(Counter)
    pass_files = defaultdict(list)
    ai_dir = root / "annotations/ai"
    matches = sorted(p for p in ai_dir.glob("*") if p.is_dir() and not p.is_symlink())
    passes = 0
    if not matches:
        issues.append(f"No match metadata found under {ai_dir}")
    for match in matches:
        try:
            metadata, _ = read_input(root, (match / "metadata.json").relative_to(root))
            runs = metadata["passes"]
            video = video_link(match.name, metadata.get("youtube_id"))
        except INPUT_ERRORS as exc:
            issues.append(f"AI match {match.name} — {exc}")
            continue
        for run in runs:
            try:
                # Catalog label paths are relative to their physical match folder.
                draft, _ = read_input(match, run["labels"])
                counts = Counter(row["label"] for row in draft["annotations"])
                ai[video].update(counts)
                pass_files[video].append(repo_path(match / run["labels"]))
                passes += 1
            except INPUT_ERRORS as exc:
                issues.append(f"AI pass in {match.name} — {exc}")
    if passes:
        return LabelCollection(f"AI draft marks ({passes} passes read)",
                               repo_path(ai_dir / "<match>/metadata.json"), ai, pass_files)


def class_view_source(path, root):
    """The resolved selection a class view filters, or None for other manifests."""
    try:
        source = json.loads(path.read_bytes()).get("source_manifest")
    except (OSError, ValueError, AttributeError):
        return None
    return (root / source).resolve() if source else None


def selections(root, focus, issues):
    directory = root / "dataset-manifests"
    versions = {}
    # Pinned checkpoint manifests can have a checkpoint filename. Ignore adjacent
    # review ledgers, provenance and nested backups of source annotations.
    # Old folder names are compatibility symlinks to the same selections.
    paths = {path.resolve() for path in directory.glob("*/*.json")} | {focus}
    for path in sorted(paths):
        try:
            if path != focus and "manifest" not in path.name:
                header = json.loads(path.read_bytes())
                if not isinstance(header, dict) or not {"dataset_id", "schema_version"} <= header.keys():
                    continue
            manifest = load_manifest(path)
            summary = classifier_inventory(manifest, root)
            summary["unit"] = manifest["unit"]
            if path == focus:
                for video in summary["videos"]:
                    source = manifest["sources"][video["source_id"]]
                    video["title"] = video_link(video["title"], source.get("youtube_id"))
            versions[path] = summary
        except INPUT_ERRORS as exc:
            issues.append(f"{path.relative_to(root)} — {exc}")
    return versions


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(x).replace("|", r"\|").replace("\n", " ") for x in cells) + " |"

    print(line(headers))
    print(line(["---"] * len(headers)))
    for row in rows:
        print(line(row))
    print()


def label_cells(counts, classes, supported=None):
    cells = [f"{counts.get(c, 0):,}" if supported is None or c in supported else "—" for c in classes]
    return [*cells, f"{sum(counts.values()):,}"]


def origins(summary):
    return ", ".join(f"{n:,} {key.upper() if key == 'ai' else key}"
                     for key, n in sorted(summary["by_origin"].items()))


def report(focus):
    root = REPO / "datasets"
    issues = []
    versions = selections(root, focus, issues)
    current = versions.get(focus)
    drafts = ai_sources(root, issues)
    classes = dict.fromkeys(current["classes"] if current else ())
    for version in versions.values():
        classes.update(dict.fromkeys(version["classes"]))
    version_classes = list(classes)
    if drafts:
        for counts in drafts.videos.values():
            classes.update(dict.fromkeys(counts))
    columns = [*classes, "Total"]
    print("# Tennis data inventory\n")
    print(f"Generated {datetime.now().astimezone().isoformat(timespec='minutes')}. "
          f"Source breakdown uses {repo_path(focus)}. Paths are relative to the repository root.\n")
    if issues:
        print("**Partial inventory.** Counts below cover readable inputs.\n")
        for issue in issues:
            print(f"- {issue}")
        print()
    print("## Labels by class\n")
    rows = []
    if current:
        rows.append([f"Selected {current['unit']}s", *label_cells(current["by_label"], classes, current["classes"]),
                     repo_path(focus)])
        # Class views of the focused selection, such as its stroke-only view, are subsets. Archived views repeat them.
        for view_path, view in versions.items():
            if (view_path != focus and not view_path.parent.name.startswith("archive-")
                    and class_view_source(view_path, root) == focus):
                rows.append(["Stroke-only view (subset)", *label_cells(view["by_label"], classes, view["classes"]),
                             repo_path(view_path)])
    if drafts:
        totals = Counter()
        for counts in drafts.videos.values():
            totals.update(counts)
        rows.append([drafts.title, *label_cells(totals, classes), drafts.location])
    table(["Label collection", *columns, "Repository-relative path"], rows)
    print("AI passes can mark the same shot. Dataset versions can reuse earlier labels "
          "and include reviewed background windows stored with the version.\n")
    print("## Labels selected by dataset version\n")
    rows = []
    for path, version in versions.items():
        rows.append([repo_path(path), version["unit"],
                     *label_cells(version["by_label"], version_classes, version["classes"]),
                     *(f"{version['splits'][s]['shot_events']:,}" for s in SPLITS),
                     version["labeled_video_files"], origins(version)])
    table(["Manifest", "Unit", *version_classes, "Total", *SPLITS, "Videos", "Label origin"], rows)
    if current:
        print("## Selected labels by split\n")
        table(["Split", *current["classes"], "Total", "Label origin"], (
            [s, *label_cells(v["by_label"], current["classes"]), origins(v)]
            for s, v in current["splits"].items()
        ))
        print("## Selected labels by source video\n")
        videos = sorted(current["videos"], key=lambda v: (-v["shot_events"], v["source_id"]))
        table(["Video", "Source ID", "Split", *current["classes"], "Total"], (
            [v["title"], v["source_id"], v["split"], *label_cells(v["by_label"], current["classes"])]
            for v in videos if v["shot_events"]
        ))
    if drafts:
        print(f"## {drafts.title} by source video\n")
        ordered = sorted(drafts.videos.items(), key=lambda item: (-sum(item[1].values()), item[0]))
        table(["Video", *columns, "Label files"], (
            [name, *label_cells(counts, classes), ", ".join(drafts.files_by_video[name])]
            for name, counts in ordered
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Manifest to break down by source video")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    if manifest_path.parent.parent != REPO / "datasets/dataset-manifests":
        parser.error("Choose a manifest in a local datasets/dataset-manifests/<version> directory")
    report(manifest_path)
