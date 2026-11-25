"""Verify independently distributed runtime assets and the licensed local template."""

from hashlib import file_digest
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_manifest(*, smplx_path=None):
    manifest = json.loads((PACKAGE / "manifest.json").read_text(encoding="utf-8"))
    checks = [(PACKAGE / row["path"], row) for row in manifest["files"]]
    neutral = manifest["external_neutral_template"]
    checks.append((Path(smplx_path) if smplx_path else PACKAGE / neutral["path"], neutral))
    for path, row in checks:
        if not path.is_file() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Unified v1 manifest verification failed for {path.resolve()}")
    return manifest
