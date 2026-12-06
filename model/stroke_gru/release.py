"""Identity and verified ONNX files shared by the browser and Python releases."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


ASSET_DIR = Path(__file__).with_name("browser-assets")
MANIFEST = json.loads((ASSET_DIR / "manifest.json").read_bytes())


def asset_directory(directory=None):
    path = (directory or os.environ.get("TENNIS_SHOT_CLASSIFIER_MODEL_DIR")
            or os.environ.get("TENNIS_RECOGNITION_MODEL_DIR"))
    return Path(path).expanduser() if path else ASSET_DIR


def verify_assets(directory=None, *, install_missing=False):
    directory = asset_directory(directory)
    if install_missing:
        directory.mkdir(parents=True, exist_ok=True)
    for name, expected in MANIFEST["assets"].items():
        path = directory / name
        if install_missing and not path.exists() and directory != ASSET_DIR:
            data = (ASSET_DIR / name).read_bytes()
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Bundled model checksum mismatch: {name}")
            handle = NamedTemporaryFile(dir=directory, delete=False)
            temporary = Path(handle.name)
            try:
                with handle:
                    handle.write(data)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        elif sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Fused model checksum mismatch: {path}")
    return directory
