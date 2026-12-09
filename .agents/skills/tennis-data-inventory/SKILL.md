---
name: tennis-data-inventory
description: Report the state of the tennis-shot-classifier data, including label counts by class, how many labels each local dataset version selects, and which source videos contributed them.
---

# Tennis data inventory

Read [local-data.md](local-data.md) in this skill's folder. It names the current classifier selection, explains manifests and archived selections, and lists the local data layout. For an unqualified request, use the current selection it names (the `training-manifest.json` the release was trained on), not the folder named `current-four-class`. If it describes several selections, name the one used for the source breakdown. A user can also name a version or video.

Run the documented `python3 -m model.training.dataset_inventory <manifest>` command for the selected manifest. Then generate the full Markdown report from the repository root, passing the same manifest path:

```sh
python3 .agents/skills/tennis-data-inventory/scripts/inventory.py <manifest>
```

Lead with the selected class counts, split totals and label origin. Count cataloged AI passes in draft marks. Alternate passes can mark the same shot. Versions can reuse the same rows. Keep original classes such as `neutral`, `unsure`, and `no_shot` distinct.

In both chat and the saved report, include a **Repository-relative path** column in the label-count table. Put each collection’s path on the same row as its class counts and total. When reporting the November 30 selection (`current-four-class/`), include its stroke-only view as a subset row. Show the match directory pattern for AI drafts and the exact pass files in the per-video report. Use repository-relative manifest paths in the dataset-version table as well.

Include each local manifest selection and the source-video breakdown. Use the manifest filename to distinguish revisions with a shared dataset ID. For a long report, save the full output under `outputs/runs/`, link it, and summarize the largest sources in chat. For a named video or version, narrow the answer to the requested rows. Report unavailable inputs and identify any partial counts. Manifest membership establishes selected labels or windows. A claim about windows actually used by a training run also requires its export and run records.
