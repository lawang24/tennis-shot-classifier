"""Keep a second copy of each completed training checkpoint in trained-models/."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]


def publish_checkpoint(run_directory: Path, checkpoint: Path) -> Path:
    run = run_directory.resolve()
    runs_root = ROOT / "outputs/runs"
    if run.is_relative_to(runs_root) and run != runs_root:
        key = run.relative_to(runs_root)
    else:
        # External exports can share a directory name across unrelated projects.
        path_hash = sha256(bytes(run)).hexdigest()[:12]
        key = Path("external") / f"{run.name}-{path_hash}"

    folder = ROOT / "trained-models" / key
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / checkpoint.name
    with TemporaryDirectory(dir=folder) as scratch:
        staged = Path(scratch) / checkpoint.name
        copyfile(checkpoint, staged)
        staged.replace(target)
    return target
