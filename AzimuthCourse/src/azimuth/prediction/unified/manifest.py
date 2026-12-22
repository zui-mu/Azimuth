"""Verify the course runtime source and external asset identities."""

from hashlib import file_digest
import json
from pathlib import Path

from azimuth.core.assets import asset_path, course_root, digest, verify_all_assets

PACKAGE = Path(__file__).resolve().parent


def verify_manifest(*, smplx_path=None):
    manifest = json.loads((course_root() / "configs" / "unified_manifest.json").read_text(encoding="utf-8"))
    for row in manifest["files"]:
        path = course_root() / row["path"]
        if not path.is_file() or path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Course Unified v1 source verification failed for {path.resolve()}")
    verify_all_assets()
    neutral = manifest["external_neutral_template"]
    path = Path(smplx_path) if smplx_path else asset_path("smplx_neutral")
    if not path.is_file() or path.stat().st_size != neutral["bytes"] or digest(path) != neutral["sha256"]:
        raise ValueError(f"Course Unified v1 manifest verification failed for {path.resolve()}")
    if manifest.get("line_ending") != "LF":
        raise ValueError("Course manifest must declare LF line endings")
    return manifest
