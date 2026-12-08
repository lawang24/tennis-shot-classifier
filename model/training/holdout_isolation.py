"""Keep benchmark recordings and their variants out of fitting and model selection."""

import json
from pathlib import Path


def continuous_suites():
    return json.loads(Path(__file__).with_name("continuous_suites.json").read_bytes())


def _identities(source_id, source):
    return {
        (kind, value) for kind, value in (
            ("source ID", source_id),
            ("source ID", source.get("id")),
            ("recording group", source.get("split_group")),
            ("media SHA-256", source["media"].get("sha256")),
            ("YouTube ID", source.get("youtube_id")),
        ) if value
    }


def verify_holdout_isolation(manifest):
    from model.training.locked_benchmark import load_benchmark

    reserved = set()
    for source_id, source in load_benchmark()["sources"].items():
        reserved.update(_identities(source_id, source))

    for suite in continuous_suites().values():
        for source_id, source in suite["sources"].items():
            reserved.update(_identities(source_id, source))

    for source_id, source in manifest["sources"].items():
        if source["split"] in ("train", "validation"):
            overlap = _identities(source_id, source) & reserved
            if overlap:
                kind, value = min(overlap)
                raise ValueError(
                    f"Locked test recording in {source['split']}: {source_id} ({kind}: {value})"
                )

    # Materialized tables can place an event into a different partition than its source.
    for split in ("train", "validation"):
        partition = manifest["splits"].get(split, {})
        source_ids = set(partition.get("source_ids", []))
        source_ids.update(event["source_id"] for event in partition.get("events", []))
        for source_id in source_ids:
            if manifest["sources"][source_id]["split"] != split:
                raise ValueError(f"Recording {source_id} belongs to a different split than {split}")
