"""Explicit asset-root resolution and identity checks for the course runtime.

Two layouts share one set of logical asset IDs and content hashes:
- development: authoritative project-root paths (``path`` in the manifest);
- standalone: course-local layout (``course_path`` in the manifest).
Standalone mode never falls back to the development paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock

_MODES = ("development", "standalone")
_RESOLVER = None
_LOCK = Lock()


class AssetError(ValueError):
    pass


def course_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_root(root: Path) -> Path:
    if root.parent.name == "azimuth-course":
        return root.parents[2]
    return root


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


@dataclass(frozen=True)
class UnifiedAssetFiles:
    config: Path
    dwpose: Path
    local: Path
    local_constants: Path
    palm_regions: Path
    yolox: Path

    def path(self, name: str) -> Path:
        mapping = {
            "config.json": self.config, "dw-ll_ucoco_384.onnx": self.dwpose,
            "local.pt": self.local, "local_constants.json": self.local_constants,
            "palm_regions.json": self.palm_regions, "yolox_l.onnx": self.yolox,
        }
        if name not in mapping:
            raise AssetError(f"Unknown unified asset file {name!r}")
        return mapping[name]


class AssetResolver:
    """Resolve logical IDs and verify bytes/hash in an explicit layout mode."""

    def __init__(self, root, manifest, *, mode="development", manifest_path=None):
        if mode not in _MODES:
            raise AssetError(f"Unsupported course asset mode {mode!r}; use {_MODES}")
        self.root = Path(root).resolve()
        self.manifest = manifest
        self.mode = mode
        self.manifest_path = Path(manifest_path) if manifest_path else None

    def entry(self, name: str):
        assets = self.manifest.get("assets")
        if not isinstance(assets, dict) or name not in assets:
            raise AssetError(f"Unknown course asset id {name!r}")
        return assets[name]

    def relative_path(self, name: str) -> str:
        entry = self.entry(name)
        key = "course_path" if self.mode == "standalone" else "path"
        relative = entry.get(key)
        if not relative:
            if self.mode == "standalone":
                raise AssetError(
                    f"Course asset {name} has no standalone course_path; add the expected "
                    f"file under AzimuthCourse/assets using configs/assets_manifest.json")
            raise AssetError(f"Course asset {name} has no development path")
        return relative

    def path(self, name: str) -> Path:
        entry = self.entry(name)
        relative = self.relative_path(name)
        base = (course_root().resolve()
                if self.mode == "development" and entry.get("development_base") == "course"
                else self.root)
        path = (base / relative).resolve()
        if base == self.root:
            try:
                path.relative_to(self.root)
            except ValueError as exc:
                raise AssetError(
                    f"Course asset escapes configured asset root ({self.mode}): {name} -> {path}") from exc
        else:
            try:
                path.relative_to(course_root().resolve())
            except ValueError as exc:
                raise AssetError(
                    f"Course-local development asset escapes course root: {name} -> {path}") from exc
        if not path.is_file():
            hint = (
                f" expected standalone file {self.root / entry.get('course_path', '<missing course_path>')}"
                if self.mode == "standalone" else
                f" expected development file {path}"
            )
            raise AssetError(
                f"Course asset missing: {name} ({self.mode});{hint}; "
                f"see configs/assets_manifest.json")
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise AssetError(
                f"Course asset identity mismatch: {name} ({self.mode}) at {path}; "
                f"expected {entry['bytes']} bytes sha256={entry['sha256']}")
        return path

    def verify_all(self):
        return {name: self.path(name) for name in sorted(self.manifest["assets"])}

    def unified_files(self) -> UnifiedAssetFiles:
        return UnifiedAssetFiles(
            config=self.path("unified.config"),
            dwpose=self.path("unified.dwpose"),
            local=self.path("unified.local"),
            local_constants=self.path("unified.local_constants"),
            palm_regions=self.path("unified.palm_regions"),
            yolox=self.path("unified.yolox_l"),
        )

    def configured_paths(self):
        out = {}
        for name in sorted(self.manifest["assets"]):
            entry = self.entry(name)
            base = (course_root().resolve()
                    if self.mode == "development" and entry.get("development_base") == "course"
                    else self.root)
            out[name] = str(base / self.relative_path(name))
        return out


def _course_manifest_path() -> Path:
    return course_root() / "configs" / "assets_manifest.json"


def _load_manifest():
    path = _course_manifest_path()
    return json.loads(path.read_text(encoding="utf-8")), path


def configure_asset_root(root=None, mode=None, *, manifest_path=None):
    """Configure an explicit asset mode/root; does not fall back between modes."""
    global _RESOLVER
    if (course_root() / "configs/standalone.flag").is_file():
        if mode not in (None, "standalone"):
            raise AssetError("Installed package requires standalone mode")
        mode = "standalone"
        if root is None:
            root = course_root()
    selected_mode = mode or os.environ.get("AZIMUTH_COURSE_ASSET_MODE") or "development"
    if selected_mode not in _MODES:
        raise AssetError(f"Unsupported course asset mode {selected_mode!r}; use {_MODES}")
    if manifest_path is not None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        manifest_path = Path(manifest_path)
    else:
        manifest, manifest_path = _load_manifest()
    if root is not None:
        configured = Path(root).resolve()
    elif os.environ.get("AZIMUTH_COURSE_ASSET_ROOT"):
        configured = Path(os.environ["AZIMUTH_COURSE_ASSET_ROOT"]).resolve()
    elif selected_mode == "standalone":
        configured = course_root().resolve()
    else:
        configured = _default_root(course_root()).resolve()
    resolver = AssetResolver(configured, manifest, mode=selected_mode, manifest_path=manifest_path)
    with _LOCK:
        _RESOLVER = resolver
    return resolver


def get_asset_resolver() -> AssetResolver:
    global _RESOLVER
    if _RESOLVER is None:
        configure_asset_root()
    return _RESOLVER


def get_asset_root() -> Path:
    return get_asset_resolver().root


def asset_root() -> Path:
    return get_asset_root()


def asset_mode() -> str:
    return get_asset_resolver().mode


def asset_entry(name: str):
    return get_asset_resolver().entry(name)


def asset_path(name: str) -> Path:
    return get_asset_resolver().path(name)


def verify_asset(name: str) -> Path:
    return asset_path(name)


def verify_all_assets():
    resolver = get_asset_resolver()
    if resolver.mode == "standalone":
        # Blender validates its licensed rig on export, not on CPU inference.
        return {k: resolver.path(k) for k in sorted(resolver.manifest["assets"])
                if k != "blender.authoring_rig"}
    return resolver.verify_all()


def asset_hash(name: str) -> str:
    return asset_entry(name)["sha256"]


def unified_asset_files() -> UnifiedAssetFiles:
    return get_asset_resolver().unified_files()


def unified_assets_dir() -> Path:
    """Legacy helper; standalone layouts place unified files in multiple directories."""
    names = sorted(name for name in get_asset_resolver().manifest["assets"]
                   if name.startswith("unified."))
    paths = [asset_path(name) for name in names]
    parents = {path.parent.resolve() for path in paths}
    if len(parents) != 1:
        raise AssetError(
            "Unified assets are not in one directory in this layout; use unified_asset_files()")
    return paths[0].parent


def configured_paths():
    return get_asset_resolver().configured_paths()


def asset_status_manifest():
    resolver = get_asset_resolver()
    rows = []
    for name in sorted(resolver.manifest["assets"]):
        entry = resolver.entry(name)
        rows.append({
            "logical_id": name,
            "development_path": entry.get("path"),
            "standalone_path": entry.get("course_path"),
            "bytes": entry.get("bytes"),
            "sha256": entry.get("sha256"),
            "purpose": entry.get("purpose"),
            "source": entry.get("source"),
            "license": entry.get("license"),
            "distribution_status": entry.get("distribution_status"),
        })
    return {"mode": resolver.mode, "root": str(resolver.root), "assets": rows}


class AssetStore:
    """Backward-compatible explicit-root store used by tests."""

    def __init__(self, root, manifest_path):
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def verify(self):
        return AssetResolver(self.root, self.manifest, mode="development",
                             manifest_path=self.manifest_path).verify_all()
