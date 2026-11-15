"""Validate the version 2 pose catalog shared by rendering and training."""

from hashlib import sha256
from pathlib import Path
import re


ROLES = ("train", "validation", "test")
_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"} | {
    f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "123456789¹²³"
}


def safe_id(value):
    """Accept a single portable Windows and POSIX file name."""
    return (
        isinstance(value, str) and bool(value)
        and not value.endswith((".", " "))
        and not re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        and value.split(".", 1)[0].rstrip().upper() not in _DEVICE_NAMES
    )


def _relative_file(project, value):
    if not isinstance(value, str) or not all(safe_id(part) for part in value.split("/")):
        raise ValueError(f"Invalid project-relative path {value!r}")
    path = (project / value).resolve()
    if not path.is_relative_to(project):
        raise ValueError(f"Capture path leaves the project: {value!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def validate_pose_catalog(project, manifest):
    """Return the declared splits and resolved label paths after verifying both source files."""
    if manifest.get("format_version") != 2:
        raise ValueError("Expected pose catalog format 2")
    project = Path(project).resolve()
    splits = manifest.get("pose_splits")
    if not isinstance(splits, dict) or set(splits) != set(ROLES):
        raise ValueError("Expected train, validation, and test pose splits")
    if any(not isinstance(splits[role], list) or not splits[role] for role in ROLES):
        raise ValueError("Each pose split must be a nonempty list")
    ids = [pose for role in ROLES for pose in splits[role]]
    if not all(safe_id(pose) for pose in ids):
        raise ValueError("Invalid pose ID in the splits")
    if len({pose.casefold() for pose in ids}) != len(ids):
        raise ValueError("Pose splits must be disjoint and have unique IDs")
    poses = manifest.get("poses")
    files = manifest.get("pose_files")
    sources = manifest.get("sources")
    if (not isinstance(poses, list) or len(poses) != len(ids) or not all(safe_id(pose) for pose in poses)
        or set(poses) != set(ids) or not isinstance(files, dict) or set(files) != set(ids)
        or not isinstance(sources, dict) or set(sources) != set(ids)):
        raise ValueError("Pose splits, files, and source fingerprints must cover the same IDs")

    groups = {}
    source_paths = set()
    paths = {}
    for role in ROLES:
        for pose in splits[role]:
            record = files[pose]
            if not isinstance(record, dict) or record.get("origin") not in ("pilot", "expanded"):
                raise ValueError(f"Invalid origin for {pose}")
            group = record.get("group_id")
            if not safe_id(group):
                raise ValueError(f"Invalid source group for {pose}")
            if groups.setdefault(group.casefold(), role) != role:
                raise ValueError(f"Pose group crosses splits: {group}")
            fingerprints = sources[pose]
            if not isinstance(fingerprints, dict) or set(fingerprints) != {"", "_pose"}:
                raise ValueError(f"Missing source fingerprints for {pose}")
            for field, suffix in (("label", "_pose"), ("geometry", "")):
                path = _relative_file(project, record.get(field))
                identity = str(path).casefold()
                if identity in source_paths:
                    raise ValueError(f"Repeated pose source path: {path}")
                source_paths.add(identity)
                if sha256(path.read_bytes()).hexdigest() != fingerprints[suffix]:
                    raise ValueError(f"{field.capitalize()} fingerprint mismatch for {pose}")
                if field == "label":
                    paths[pose] = path
    return splits, paths
