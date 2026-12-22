"""Explicit asset-root resolution and identity checks for the course runtime."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock

_CONFIG = None
_ROOT = None
_LOCK = Lock()


class AssetError(ValueError):
    pass


def course_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_root(root: Path) -> Path:
    if root.parent.name == "azimuth-course":
        return root.parents[2]
    return root


def configure_asset_root(root=None):
    global _CONFIG, _ROOT
    base = course_root()
    configured = Path(root).resolve() if root is not None else None
    if configured is None:
        env = os.environ.get("AZIMUTH_COURSE_ASSET_ROOT")
        configured = Path(env).resolve() if env else _default_root(base).resolve()
    with _LOCK:
        _ROOT = configured
        _CONFIG = None
    return get_asset_root()


def _load_config():
    global _CONFIG
    if _CONFIG is None:
        path = course_root() / "configs" / "assets_manifest.json"
        _CONFIG = json.loads(path.read_text(encoding="utf-8"))
    return _CONFIG


def get_asset_root() -> Path:
    if _ROOT is None:
        configure_asset_root()
    return _ROOT


def asset_root() -> Path:
    return get_asset_root()


def digest(path: Path) -> str:
    hasher = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def file_matches(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    path = Path(path)
    return (path.is_file() and path.stat().st_size == expected_bytes
            and digest(path) == expected_sha256)


def asset_entry(name: str):
    config = _load_config()
    entries = config["assets"]
    if name not in entries:
        raise AssetError(f"Unknown course asset id {name!r}")
    return entries[name]


def asset_path(name: str) -> Path:
    entry = asset_entry(name)
    root = get_asset_root()
    path = (root / entry["path"]).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise AssetError(f"Course asset escapes configured asset root: {name}") from exc
    if not path.is_file():
        raise AssetError(f"Course asset missing: {name} at {path}")
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise AssetError(f"Course asset identity mismatch: {name} at {path}")
    return path


def verify_asset(name: str) -> Path:
    return asset_path(name)


def verify_all_assets():
    config = _load_config()
    return {name: asset_path(name) for name in sorted(config["assets"])}


def asset_hash(name: str) -> str:
    return asset_entry(name)["sha256"]


def unified_assets_dir() -> Path:
    names = sorted(name for name in _load_config()["assets"] if name.startswith("unified."))
    paths = [asset_path(name) for name in names]
    parents = {path.parent.resolve() for path in paths}
    if len(parents) != 1:
        raise AssetError("Unified frontend assets must share one directory")
    return paths[0].parent


def configured_paths():
    config = _load_config()
    return {name: str(get_asset_root() / entry["path"]) for name, entry in sorted(config["assets"].items())}


class AssetStore:
    """Small explicit-root store used by unit tests and the runtime."""

    def __init__(self, root, manifest_path):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def verify(self):
        out = {}
        for name, entry in self.manifest["assets"].items():
            path = (self.root / entry["path"]).resolve()
            try:
                path.relative_to(self.root)
            except ValueError as exc:
                raise AssetError(f"Asset escapes root: {name}") from exc
            if not path.is_file():
                raise AssetError(f"Asset missing: {name} at {path}")
            if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
                raise AssetError(f"Asset identity mismatch: {name} at {path}")
            out[name] = path
        return out
