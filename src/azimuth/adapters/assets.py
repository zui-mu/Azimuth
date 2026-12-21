"""Explicit read-only runtime asset resolution.

Supports exactly two manifest identities:
- legacy_13 (R3-A/R3-B manifest, bytes/hash unchanged)
- compact_10 (R3-C expanded runtime layout, v1)

No automatic discovery, mtime selection, or silent fallback is performed.
Logical ids and relative paths are validated against the selected manifest; both
variants resolve to the same semantic roles for the shared inference pipeline.
"""

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Mapping


EXPECTED_MANIFEST_SHA256 = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"
EXPECTED_COMPACT_MANIFEST_SHA256 = "53fda25c2b6b97cf80bbb2827a7b0dfd13881d3a62c8c0412ea06b7793729241"
EXPECTED_LOGICAL_IDS = frozenset({
    "smplx_neutral_template", "chair_cad", "upper_landmark_weights",
    "pose_mesh_contact_stage4", "upper_encoder", "lower_encoder",
    "expanded_selection_outcome", "expanded_decision", "expanded_weights",
    "expanded_training_manifest", "geometry_decision", "geometry_weights",
    "geometry_training_manifest",
})
COMPACT_LOGICAL_IDS = frozenset({
    "human.neutral_template", "furniture.chair", "weights.upper_encoder",
    "weights.lower_encoder", "weights.expanded", "metadata.expanded_outcome",
    "metadata.expanded_decision", "metadata.expanded_training",
    "metadata.geometry_decision", "metadata.geometry_training",
})
COMPACT_PATHS = {
    "human.neutral_template": "human/neutral_template.npz",
    "furniture.chair": "furniture/chair.json",
    "weights.upper_encoder": "weights/upper_encoder.pt",
    "weights.lower_encoder": "weights/lower_encoder.pt",
    "weights.expanded": "weights/expanded.pt",
    "metadata.expanded_outcome": "metadata/expanded_outcome.json",
    "metadata.expanded_decision": "metadata/expanded_decision.json",
    "metadata.expanded_training": "metadata/expanded_training.json",
    "metadata.geometry_decision": "metadata/geometry_decision.json",
    "metadata.geometry_training": "metadata/geometry_training.json",
}
COMPACT_SOURCE_IDS = {
    "human.neutral_template": "smplx_neutral_template",
    "furniture.chair": "chair_cad",
    "weights.upper_encoder": "upper_encoder",
    "weights.lower_encoder": "lower_encoder",
    "weights.expanded": "expanded_weights",
    "metadata.expanded_outcome": "expanded_selection_outcome",
    "metadata.expanded_decision": "expanded_decision",
    "metadata.expanded_training": "expanded_training_manifest",
    "metadata.geometry_decision": "geometry_decision",
    "metadata.geometry_training": "geometry_training_manifest",
}
LEGACY_ROLE_IDS = {
    "neutral_template": "smplx_neutral_template", "chair": "chair_cad",
    "upper_encoder": "upper_encoder", "lower_encoder": "lower_encoder",
    "expanded_weights": "expanded_weights", "expanded_outcome": "expanded_selection_outcome",
    "expanded_decision": "expanded_decision", "expanded_training": "expanded_training_manifest",
    "geometry_decision": "geometry_decision", "geometry_training": "geometry_training_manifest",
    "legacy_upper_landmark": "upper_landmark_weights",
    "legacy_stage4": "pose_mesh_contact_stage4",
    "legacy_geometry_weights": "geometry_weights",
}
COMPACT_ROLE_IDS = {
    "neutral_template": "human.neutral_template", "chair": "furniture.chair",
    "upper_encoder": "weights.upper_encoder", "lower_encoder": "weights.lower_encoder",
    "expanded_weights": "weights.expanded", "expanded_outcome": "metadata.expanded_outcome",
    "expanded_decision": "metadata.expanded_decision", "expanded_training": "metadata.expanded_training",
    "geometry_decision": "metadata.geometry_decision", "geometry_training": "metadata.geometry_training",
}
ROLE_MAP = {"legacy-13": LEGACY_ROLE_IDS, "compact-10": COMPACT_ROLE_IDS}
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "runtime_assets.json"

BUSINESS_MEMBER_FIELDS = frozenset({
    "template", "rig", "neutral_pose", "joint_limits",
    "cad", "surfaces", "authoring_blend", "authoring_pose",
    "blend", "pose", "source_certificate",
})
BUSINESS_HASH_BINDINGS = {
    "template": "sha256", "cad": "cad_sha256", "surfaces": "surface_sha256",
    "pose": "pose_sha256", "source_certificate": "source_certificate_sha256",
}
HISTORICAL_PROVENANCE_FIELDS = frozenset({
    "source", "source_binding", "source_pose", "original_certificate", "compiled_case", "source_blend",
})


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_sha256(value, label):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid runtime asset sha256 for {label}")


def _parse_manifest(raw, digest, manifest_file):
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid runtime asset manifest JSON: {exc}") from exc
    entries = manifest.get("assets")
    if digest == EXPECTED_MANIFEST_SHA256:
        variant, allowed, count = "legacy-13", EXPECTED_LOGICAL_IDS, 13
    elif digest == EXPECTED_COMPACT_MANIFEST_SHA256:
        variant, allowed, count = "compact-10", COMPACT_LOGICAL_IDS, 10
        if (manifest.get("schema_version"), manifest.get("manifest_id"), manifest.get("manifest_version"),
                manifest.get("stage"), manifest.get("asset_count")) != (1, "azimuth.expanded.compact", "R3-C-v1", "R3-C", 10):
            raise ValueError("Compact runtime asset manifest schema/id/version mismatch")
    else:
        raise ValueError(f"Runtime asset manifest identity changed: {digest} != {EXPECTED_MANIFEST_SHA256}/{EXPECTED_COMPACT_MANIFEST_SHA256}")
    if not isinstance(entries, list) or len(entries) != count:
        raise ValueError(f"Runtime asset manifest must declare exactly {count} assets for {variant}")
    parsed = []
    seen_ids, seen_paths = set(), set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Runtime asset manifest entry must be an object")
        logical_id = entry.get("logical_id")
        rel = entry.get("path")
        expected_sha = entry.get("expected_sha256")
        if logical_id not in allowed or logical_id in seen_ids:
            raise ValueError(f"Invalid or duplicate runtime asset logical id for {variant}: {logical_id!r}")
        seen_ids.add(logical_id)
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or "\\" in rel:
            raise ValueError(f"Invalid runtime asset relative path for {logical_id}: {rel!r}")
        if rel in seen_paths:
            raise ValueError(f"Duplicate runtime asset relative path: {rel!r}")
        seen_paths.add(rel)
        _validate_sha256(expected_sha, logical_id)
        if variant == "compact-10":
            if COMPACT_PATHS[logical_id] != rel:
                raise ValueError(f"Compact runtime asset layout mismatch for {logical_id}: {rel!r}")
            if entry.get("role") != logical_id:
                raise ValueError(f"Compact runtime asset role mismatch for {logical_id}")
            if entry.get("source_asset_logical_id") != COMPACT_SOURCE_IDS[logical_id]:
                raise ValueError(f"Compact runtime asset provenance id mismatch for {logical_id}")
        parsed.append({"logical_id": logical_id, "path": rel, "expected_sha256": expected_sha})
    if seen_ids != set(allowed):
        missing = sorted(set(allowed) - seen_ids)
        raise ValueError(f"Runtime asset manifest is incomplete for {variant}: missing {missing}")
    if variant == "compact-10" and any(e["logical_id"] in EXPECTED_LOGICAL_IDS for e in parsed):
        raise ValueError("Runtime asset manifest mixes legacy logical ids into compact layout")
    return {"variant": variant, "manifest": manifest, "entries": parsed, "manifest_path": manifest_file}


def parse_runtime_manifest(manifest_path):
    manifest_file = Path(manifest_path).expanduser().resolve()
    if not manifest_file.is_file():
        raise ValueError(f"Runtime asset manifest is missing: {manifest_file}")
    raw = manifest_file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return {**_parse_manifest(raw, digest, manifest_file), "manifest_sha256": digest}


class RuntimeAssets:
    """Explicit read-only asset resolver with fail-closed identity checks."""

    def __init__(self, asset_root, manifest_path=None, path_aliases=None, alias_root=None):
        root = Path(asset_root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Asset root is not an existing directory: {root}")
        alias_base = Path(alias_root).expanduser().resolve() if alias_root is not None else root
        if not alias_base.is_dir():
            raise ValueError(f"Runtime asset alias root is not an existing directory: {alias_base}")
        manifest_file = Path(manifest_path).expanduser().resolve() if manifest_path is not None else DEFAULT_MANIFEST_PATH
        parsed = parse_runtime_manifest(manifest_file)
        entries = parsed["entries"]
        aliases = {}
        for key, value in (path_aliases or {}).items():
            aliases[str(key)] = _validate_relative_path(str(value), f"RuntimeAssets alias {key}")
        paths, expected, source, selected_paths = {}, {}, {}, {}
        for entry in entries:
            logical_id, rel, expected_sha = entry["logical_id"], entry["path"], entry["expected_sha256"]
            selected_rel = rel
            selected_root = root
            used_alias = False
            candidate = root.joinpath(*PurePosixPath(rel).parts)
            if not candidate.is_file() and logical_id in aliases:
                selected_rel = aliases[logical_id]
                selected_root = alias_base
                used_alias = True
            path = selected_root.joinpath(*PurePosixPath(selected_rel).parts).resolve()
            if not path.is_relative_to(selected_root):
                raise ValueError(f"Runtime asset escapes asset root: {logical_id} -> {selected_rel}")
            if not path.is_file():
                raise ValueError(f"Runtime asset missing: {logical_id} at {rel}")
            actual = _sha256(path)
            if actual != expected_sha:
                raise ValueError(f"Runtime asset identity mismatch: {logical_id} {actual} != {expected_sha}")
            paths[logical_id] = path
            expected[logical_id] = expected_sha
            selected_paths[logical_id] = selected_rel
            source[logical_id] = "canonical_alias" if used_alias else "legacy_manifest_path"
        self.root = root
        self.asset_root = root
        self.manifest_path = manifest_file
        self.manifest_sha256 = parsed["manifest_sha256"]
        self.variant = parsed["variant"]
        self.manifest_id = parsed["manifest"].get("manifest_id")
        self.manifest_version = parsed["manifest"].get("manifest_version")
        self.entry_count = len(paths)
        self._paths = paths
        self._expected = expected
        self._path_sources = source
        self._selected_paths = selected_paths
        self._roles = ROLE_MAP[self.variant]

    def path_source(self, logical_id):
        if logical_id not in self._path_sources:
            raise ValueError(f"Unknown runtime asset logical id: {logical_id!r}")
        return self._path_sources[logical_id]

    def path(self, logical_id):
        if logical_id not in self._paths:
            raise ValueError(f"Unknown runtime asset logical id: {logical_id!r}")
        return self._paths[logical_id]

    def role_id(self, role):
        if role not in self._roles:
            raise ValueError(f"Runtime asset role {role!r} is not declared by {self.variant}")
        return self._roles[role]

    def path_role(self, role):
        return self.path(self.role_id(role))

    def digest(self, logical_id):
        if logical_id not in self._paths:
            raise ValueError(f"Unknown runtime asset logical id: {logical_id!r}")
        return _sha256(self._paths[logical_id])

    def read_json(self, logical_id):
        return json.loads(self.path(logical_id).read_text(encoding="utf-8"))

    def read_json_role(self, role):
        return json.loads(self.path_role(role).read_text(encoding="utf-8"))

    def as_manifest(self):
        return {
            "manifest_sha256": self.manifest_sha256,
            "manifest_variant": self.variant,
            "manifest_id": self.manifest_id,
            "manifest_version": self.manifest_version,
            "entry_count": self.entry_count,
            "asset_root": str(self.root),
            "assets": {k: {"path": str(v), "relative_path": self._selected_paths.get(k),
                           "sha256": self._expected[k], "source": self._path_sources.get(k)}
                       for k, v in sorted(self._paths.items())},
        }


PROJECT_ASSET_REGISTRY_SCHEMA_VERSION = 3
PROJECT_ASSET_REGISTRY_ID = "azimuth.project_assets"
PROJECT_ASSET_REGISTRY_VERSION = "Asset-3-v1"
PROJECT_MARKER_FILES = ("AGENTS.md", "SPEC.md", "architecture.md")
RUNTIME_ASSET_KINDS = frozenset({
    "human_template", "human_asset", "furniture_asset", "model_weights", "model_metadata",
    "model_config", "pretrained_model",
})
ASSET_KINDS = RUNTIME_ASSET_KINDS | frozenset({
    "training_dataset", "supervision_asset", "scoring_asset", "reference_pose",
    "sealed_evidence", "research_artifact",
})
BUNDLE_KINDS = frozenset({
    "character_bundle", "furniture_bundle", "interaction_pose_bundle",
    "model_bundle", "dataset_bundle", "library_bundle", "sealed_bundle",
})
RUNTIME_BUNDLE_KINDS = frozenset({
    "character_bundle", "furniture_bundle", "interaction_pose_bundle", "model_bundle",
})
ALLOWED_VISIBILITIES = frozenset({
    "local_project", "local_licensed", "public_project", "restricted_license",
    "training_supervision", "scoring_sealed", "sealed_audit", "historical_audit",
})
ALLOWED_LICENSES = frozenset({
    "project_internal", "local_licensed_smplx", "third_party_local",
    "project_public", "restricted_license", "license_pending",
})
ALLOWED_LIFECYCLE_STATUSES = frozenset({
    "frozen_required", "active_project_working", "compatibility_required",
    "historical_training_output", "historical_audit_evidence",
    "frozen_or_fixed_package", "historical_archive_or_output", "regenerable_cache",
    "sealed_evidence",
})
TASK_ACCESS_POLICIES = {
    "runtime_inference": {
        "allowed_kinds": RUNTIME_ASSET_KINDS,
        "allowed_bundle_kinds": RUNTIME_BUNDLE_KINDS,
        "allowed_visibility": frozenset({"local_project", "local_licensed", "public_project"}),
        "allowed_license": frozenset({"project_internal", "local_licensed_smplx", "third_party_local", "project_public"}),
        "allowed_lifecycle": frozenset({"frozen_required", "active_project_working", "compatibility_required"}),
    },
    "training": {
        "allowed_kinds": RUNTIME_ASSET_KINDS | frozenset({"training_dataset", "supervision_asset", "reference_pose"}),
        "allowed_bundle_kinds": RUNTIME_BUNDLE_KINDS | frozenset({"dataset_bundle"}),
        "allowed_visibility": frozenset({"local_project", "local_licensed", "public_project", "restricted_license", "training_supervision"}),
        "allowed_license": frozenset({"project_internal", "local_licensed_smplx", "third_party_local", "project_public", "restricted_license"}),
        "allowed_lifecycle": frozenset({"frozen_required", "active_project_working", "compatibility_required", "historical_training_output"}),
    },
    "scoring": {
        "allowed_kinds": RUNTIME_ASSET_KINDS | frozenset({"training_dataset", "supervision_asset", "scoring_asset", "reference_pose"}),
        "allowed_bundle_kinds": RUNTIME_BUNDLE_KINDS | frozenset({"dataset_bundle"}),
        "allowed_visibility": frozenset({"local_project", "local_licensed", "public_project", "scoring_sealed"}),
        "allowed_license": frozenset({"project_internal", "local_licensed_smplx", "third_party_local", "project_public", "restricted_license"}),
        "allowed_lifecycle": frozenset({"frozen_required", "active_project_working", "compatibility_required", "historical_training_output"}),
    },
    "asset_audit": {
        "allowed_kinds": ASSET_KINDS,
        "allowed_bundle_kinds": BUNDLE_KINDS,
        "allowed_visibility": ALLOWED_VISIBILITIES,
        "allowed_license": ALLOWED_LICENSES,
        "allowed_lifecycle": ALLOWED_LIFECYCLE_STATUSES,
    },
}
TASK_ACCESS_POLICIES["candidate_replay"] = {
    **TASK_ACCESS_POLICIES["runtime_inference"],
    "allowed_kinds": RUNTIME_ASSET_KINDS | {"research_artifact"},
    "allowed_lifecycle": TASK_ACCESS_POLICIES["runtime_inference"]["allowed_lifecycle"]
                         | {"historical_training_output"},
}
_IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_REGISTRY_ROOT_KEYS = frozenset({"project_root", "asset_root", "root"})


def _is_link_like(path):
    path = Path(path)
    try:
        if path.is_symlink():
            return True
        if hasattr(os.path, "isjunction"):
            try:
                if os.path.isjunction(path):
                    return True
            except OSError:
                pass
        if path.exists():
            st = os.lstat(path)
            if getattr(st, "st_file_attributes", 0) & 0x400:
                return True
    except OSError:
        return True
    return False


def _validate_relative_path(value, label):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"Invalid project asset relative path for {label}: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(p in ("", ".", "..") for p in path.parts):
        raise ValueError(f"Invalid project asset relative path for {label}: {value!r}")
    return path.as_posix()


def _assert_no_link_components(root, path, label):
    root = Path(root); path = Path(path)
    try:
        rel = path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label} escapes trusted root: {path}") from exc
    cur = root
    if _is_link_like(cur):
        raise ValueError(f"{label} trusted root must not be a link: {cur}")
    for part in rel.parts:
        cur = cur / part
        if cur.exists() or cur.is_symlink():
            if _is_link_like(cur):
                raise ValueError(f"{label} traverses symlink/junction/reparse component: {cur}")


def _resolve_beneath(root, relative_path, *, must_exist, expect_file=False, label="path"):
    root = Path(root)
    path = root.joinpath(*PurePosixPath(relative_path).parts)
    _assert_no_link_components(root, path, label)
    try:
        resolved = path.resolve(strict=must_exist)
    except OSError as exc:
        raise ValueError(f"{label} cannot be resolved: {path}: {exc}") from exc
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{label} escapes asset root: {path}")
    if must_exist and expect_file and not resolved.is_file():
        raise ValueError(f"{label} is missing or not a regular file: {path}")
    return resolved


@dataclass(frozen=True)
class ProjectContext:
    project_root: Path
    source_root: Path
    asset_root: Path
    run_root: Path | None
    project_identity: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self):
        return {
            "project_root": str(self.project_root),
            "source_root": str(self.source_root),
            "asset_root": str(self.asset_root),
            "run_root": str(self.run_root) if self.run_root is not None else None,
            "project_identity": dict(self.project_identity),
        }


def resolve_project_context(project_root=None, *, source_root=None, asset_root=None, run_root=None):
    if project_root is None:
        raise ValueError("ProjectRoot must be specified explicitly; current working directory is not used.")
    raw_project = Path(project_root).expanduser()
    if not raw_project.is_absolute():
        raise ValueError(f"ProjectRoot must be an absolute path: {raw_project}")
    if not raw_project.exists() or not raw_project.is_dir() or _is_link_like(raw_project):
        raise ValueError(f"ProjectRoot is not an existing non-link directory: {raw_project}")
    root = raw_project.resolve(strict=True)
    if not (root / ".git").is_dir():
        raise ValueError(f"ProjectRoot lacks .git directory identity marker: {root}")
    for marker in PROJECT_MARKER_FILES:
        if not (root / marker).is_file():
            raise ValueError(f"ProjectRoot lacks required marker file {marker}: {root}")
    if source_root is None:
        source_root = Path(__file__).resolve().parents[3]
    raw_source = Path(source_root).expanduser()
    if not raw_source.is_absolute():
        raw_source = root / raw_source
    if not raw_source.exists() or not raw_source.is_dir() or _is_link_like(raw_source):
        raise ValueError(f"SourceRoot is not an existing non-link directory: {raw_source}")
    src = raw_source.resolve(strict=True)
    if not src.is_relative_to(root):
        raise ValueError(f"SourceRoot must be inside ProjectRoot: {src} not under {root}")
    if asset_root is None:
        env_root = os.environ.get("AZIMUTH_ASSET_ROOT")
        asset_root = env_root if env_root else root
    raw_asset = Path(asset_root).expanduser()
    if not raw_asset.is_absolute():
        raw_asset = root / raw_asset
    if not raw_asset.exists() or not raw_asset.is_dir() or _is_link_like(raw_asset):
        raise ValueError(f"AssetRoot is not an existing non-link directory inside ProjectRoot: {raw_asset}")
    asset = raw_asset.resolve(strict=True)
    if not asset.is_relative_to(root):
        raise ValueError(f"AssetRoot must be inside ProjectRoot: {asset} not under {root}")
    run = None
    if run_root is not None:
        raw_run = Path(run_root).expanduser()
        if not raw_run.is_absolute():
            raw_run = root / raw_run
        try:
            rel_run = raw_run.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"RunRoot must be inside ProjectRoot: {raw_run}") from exc
        if not rel_run.parts or any(part in ("", ".", "..") for part in rel_run.parts):
            raise ValueError(f"Invalid RunRoot: {raw_run}")
        cur = root
        for part in rel_run.parts[:-1]:
            cur = cur / part
            if (cur.exists() or cur.is_symlink()) and _is_link_like(cur):
                raise ValueError(f"RunRoot traverses link-like parent: {cur}")
        final = root / rel_run
        if final.exists() and _is_link_like(final):
            raise ValueError(f"RunRoot must not be link-like: {final}")
        run = final
    identity = {
        "scheme": "azimuth.project-root.v1",
        "root": str(root),
        "git_dir": str((root / ".git").resolve()),
        "marker_files": list(PROJECT_MARKER_FILES),
        "digest": hashlib.sha256(("azimuth.project-root.v1\0" + root.as_posix()).encode("utf-8")).hexdigest(),
    }
    return ProjectContext(root, src, asset, run, identity)


@dataclass(frozen=True)
class AssetRef:
    logical_id: str
    version: str
    asset_kind: str
    relative_path: str
    sha256: str
    bytes: int
    source: str
    license: str
    visibility: str
    lifecycle_status: str
    compatibility: tuple[str, ...] = ()
    consumer_roles: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    legacy_relative_paths: tuple[str, ...] = ()

    def to_dict(self):
        return {
            "logical_id": self.logical_id, "version": self.version, "asset_kind": self.asset_kind,
            "relative_path": self.relative_path, "sha256": self.sha256, "bytes": self.bytes,
            "source": self.source, "license": self.license, "visibility": self.visibility,
            "lifecycle_status": self.lifecycle_status, "compatibility": list(self.compatibility),
            "consumer_roles": list(self.consumer_roles), "aliases": list(self.aliases),
            "legacy_relative_paths": list(self.legacy_relative_paths),
        }


@dataclass(frozen=True)
class ResolvedAsset:
    ref: AssetRef
    path: Path
    asset_root: Path
    project_identity: str
    manifest_sha256: str
    matched_by: str
    requested_id: str
    content_verified: bool = False
    verification_state: str = "declared"
    resolution_source: str = "registry_asset"

    def require_content_verified(self):
        if not self.content_verified:
            raise ValueError(
                f"Project asset content is not verified ({self.verification_state}): {self.ref.logical_id}@{self.ref.version}")
        return self


def verify_loaded_source_root(context):
    if not isinstance(context, ProjectContext):
        raise ValueError("verify_loaded_source_root requires ProjectContext")
    actual_source_root = Path(__file__).resolve().parents[3]
    declared = context.source_root.resolve()
    if actual_source_root != declared:
        raise ValueError(
            f"SourceRoot does not match the loaded azimuth runtime source: declared={declared} actual={actual_source_root}")
    return actual_source_root


def resolve_project_target(context, target, *, label, must_not_exist=False, allow_missing_parent=False):
    if not isinstance(context, ProjectContext):
        raise ValueError("resolve_project_target requires ProjectContext")
    raw = Path(target).expanduser()
    if not raw.is_absolute():
        raw = context.project_root / raw
    try:
        rel = raw.relative_to(context.project_root)
    except ValueError as exc:
        raise ValueError(f"{label} must be inside ProjectRoot: {raw}") from exc
    if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(f"Invalid {label}: {raw}")
    candidate = context.project_root / rel
    _assert_no_link_components(context.project_root, candidate, label)
    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(context.project_root.resolve()):
        raise ValueError(f"{label} escapes ProjectRoot: {candidate}")
    if (candidate.exists() or candidate.is_symlink()) and must_not_exist:
        raise ValueError(f"{label} already exists or is a link: {candidate}")
    if candidate.exists() and _is_link_like(candidate):
        raise ValueError(f"{label} must not be link-like: {candidate}")
    if not allow_missing_parent:
        parent = candidate.parent
        if not parent.is_dir() or _is_link_like(parent):
            raise ValueError(f"{label} parent directory is missing or link-like: {parent}")
        if not os.access(parent, os.W_OK):
            raise ValueError(f"{label} parent directory is not writable: {parent}")
    return candidate


@dataclass(frozen=True)
class BundleMember:
    role: str
    required: bool = True
    asset_id: str | None = None
    asset_version: str | None = None
    relative_path: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    note: str = ""


@dataclass(frozen=True)
class AssetBundle:
    logical_id: str
    version: str
    bundle_kind: str
    source: str
    license: str
    visibility: str
    lifecycle_status: str
    compatibility: tuple[str, ...] = ()
    consumer_roles: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    description: str = ""
    depends_on: tuple[str, ...] = ()
    members: tuple[BundleMember, ...] = ()


@dataclass(frozen=True)
class ResolvedBundleMember:
    role: str
    member: BundleMember
    path: Path
    relative_path: str
    sha256: str
    bytes: int
    asset_ref: AssetRef | None = None
    content_verified: bool = False
    verification_state: str = "declared"
    resolution_source: str = "bundle_member"


@dataclass(frozen=True)
class ResolvedBundle:
    bundle: AssetBundle
    members: tuple[ResolvedBundleMember, ...]
    digest: str
    asset_root: Path
    project_identity: str
    manifest_sha256: str
    matched_by: str
    requested_id: str
    content_verified: bool = False

    def require_content_verified(self):
        if not self.content_verified:
            raise ValueError(f"Project asset bundle content is not verified: {self.bundle.logical_id}@{self.bundle.version}")
        return self


def _parse_asset_ref(entry):
    required = ("logical_id", "version", "asset_kind", "relative_path", "sha256", "bytes",
                "source", "license", "visibility", "lifecycle_status", "compatibility",
                "consumer_roles", "aliases")
    if not isinstance(entry, dict):
        raise ValueError("Project asset entry must be an object")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"Project asset entry missing fields: {missing}")
    for bad in ("project_root", "asset_root"):
        if bad in entry:
            raise ValueError(f"Project asset manifest entry must not declare trusted root {bad!r}")
    lid = entry["logical_id"]
    if not isinstance(lid, str) or not _IDENT_RE.fullmatch(lid):
        raise ValueError(f"Invalid project asset logical_id: {lid!r}")
    version = entry["version"]
    if not isinstance(version, str) or not _IDENT_RE.fullmatch(version):
        raise ValueError(f"Invalid project asset version for {lid}: {version!r}")
    kind = entry["asset_kind"]
    if kind not in ASSET_KINDS:
        raise ValueError(f"Unsupported asset_kind for {lid}: {kind!r}")
    rel = _validate_relative_path(entry["relative_path"], lid)
    sha = entry["sha256"]
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        raise ValueError(f"Invalid project asset sha256 for {lid}")
    size = entry["bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"Invalid project asset bytes for {lid}: {size!r}")
    for field in ("source", "license", "visibility", "lifecycle_status"):
        val = entry[field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid project asset {field} for {lid}")
    if entry["license"] not in ALLOWED_LICENSES:
        raise ValueError(f"Unsupported project asset license for {lid}: {entry['license']!r}")
    if entry["visibility"] not in ALLOWED_VISIBILITIES:
        raise ValueError(f"Unsupported project asset visibility for {lid}: {entry['visibility']!r}")
    if entry["lifecycle_status"] not in ALLOWED_LIFECYCLE_STATUSES:
        raise ValueError(f"Unsupported project asset lifecycle_status for {lid}: {entry['lifecycle_status']!r}")
    def _str_list(name, allow_slash=True):
        val = entry[name]
        if not isinstance(val, list) or any(not isinstance(x, str) or not x.strip() for x in val):
            raise ValueError(f"Invalid project asset {name} for {lid}")
        for x in val:
            if not _IDENT_RE.fullmatch(x):
                raise ValueError(f"Invalid project asset {name} entry for {lid}: {x!r}")
        return tuple(val)
    aliases = _str_list("aliases")
    roles = _str_list("consumer_roles")
    compat = _str_list("compatibility")
    raw_legacy = entry.get("legacy_relative_paths", [])
    if not isinstance(raw_legacy, list):
        raise ValueError(f"Invalid project asset legacy_relative_paths for {lid}")
    legacy_paths = tuple(sorted({_validate_relative_path(item, f"{lid}.legacy_relative_paths") for item in raw_legacy}))
    return AssetRef(lid, version, kind, rel, sha, size, entry["source"].strip(), entry["license"].strip(),
                    entry["visibility"].strip(), entry["lifecycle_status"].strip(), compat, roles, aliases,
                    legacy_paths)


def _parse_bundle_member(entry, bundle_id):
    if not isinstance(entry, dict):
        raise ValueError(f"Project asset bundle member must be an object for {bundle_id}")
    allowed = {"role", "required", "asset_id", "asset_version", "relative_path", "sha256", "bytes", "note"}
    extra = set(entry) - allowed
    if extra:
        raise ValueError(f"Unsupported project asset bundle member fields for {bundle_id}: {sorted(extra)}")
    role = entry.get("role")
    if not isinstance(role, str) or not _IDENT_RE.fullmatch(role):
        raise ValueError(f"Invalid project asset bundle member role for {bundle_id}: {role!r}")
    required = entry.get("required", True)
    if not isinstance(required, bool):
        raise ValueError(f"Project asset bundle member required must be boolean for {bundle_id}/{role}")
    asset_id = entry.get("asset_id")
    if asset_id is not None:
        if not isinstance(asset_id, str) or not _IDENT_RE.fullmatch(asset_id):
            raise ValueError(f"Invalid project asset bundle member asset_id for {bundle_id}/{role}: {asset_id!r}")
    asset_version = entry.get("asset_version")
    if asset_version is not None and (not isinstance(asset_version, str) or not _IDENT_RE.fullmatch(asset_version)):
        raise ValueError(f"Invalid project asset bundle member asset_version for {bundle_id}/{role}: {asset_version!r}")
    relative_path = entry.get("relative_path")
    if relative_path is not None:
        relative_path = _validate_relative_path(relative_path, f"{bundle_id}/{role}")
    sha = entry.get("sha256")
    if sha is not None and (not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha)):
        raise ValueError(f"Invalid project asset bundle member sha256 for {bundle_id}/{role}")
    size = entry.get("bytes")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 0):
        raise ValueError(f"Invalid project asset bundle member bytes for {bundle_id}/{role}: {size!r}")
    if asset_id is None:
        if relative_path is None or sha is None or size is None:
            raise ValueError(
                f"Project asset bundle member needs asset_id or inline relative_path/sha256/bytes for {bundle_id}/{role}")
    elif relative_path is not None and sha is None:
        raise ValueError(f"Project asset bundle member with asset_id and alias path needs sha256 for {bundle_id}/{role}")
    note = entry.get("note", "")
    if not isinstance(note, str):
        raise ValueError(f"Invalid project asset bundle member note for {bundle_id}/{role}")
    return BundleMember(role, required, asset_id, asset_version, relative_path, sha, size, note)


def _parse_bundle(entry):
    required = ("logical_id", "version", "bundle_kind", "source", "license", "visibility",
                "lifecycle_status", "compatibility", "consumer_roles", "aliases", "members")
    if not isinstance(entry, dict):
        raise ValueError("Project asset bundle entry must be an object")
    missing = [k for k in required if k not in entry]
    if missing:
        raise ValueError(f"Project asset bundle entry missing fields: {missing}")
    for bad in ("project_root", "asset_root", "root"):
        if bad in entry:
            raise ValueError(f"Project asset bundle entry must not declare trusted root {bad!r}")
    lid = entry["logical_id"]
    if not isinstance(lid, str) or not _IDENT_RE.fullmatch(lid):
        raise ValueError(f"Invalid project asset bundle logical_id: {lid!r}")
    version = entry["version"]
    if not isinstance(version, str) or not _IDENT_RE.fullmatch(version):
        raise ValueError(f"Invalid project asset bundle version for {lid}: {version!r}")
    kind = entry["bundle_kind"]
    if kind not in BUNDLE_KINDS:
        raise ValueError(f"Unsupported bundle_kind for {lid}: {kind!r}")
    if entry["visibility"] not in ALLOWED_VISIBILITIES:
        raise ValueError(f"Unsupported bundle visibility for {lid}: {entry['visibility']!r}")
    if entry["license"] not in ALLOWED_LICENSES:
        raise ValueError(f"Unsupported bundle license for {lid}: {entry['license']!r}")
    if entry["lifecycle_status"] not in ALLOWED_LIFECYCLE_STATUSES:
        raise ValueError(f"Unsupported bundle lifecycle_status for {lid}: {entry['lifecycle_status']!r}")
    for field in ("source", "license", "visibility", "lifecycle_status"):
        val = entry[field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Invalid bundle {field} for {lid}")
    def _str_list(name):
        val = entry[name]
        if not isinstance(val, list) or any(not isinstance(x, str) or not x.strip() for x in val):
            raise ValueError(f"Invalid bundle {name} for {lid}")
        for x in val:
            if not _IDENT_RE.fullmatch(x):
                raise ValueError(f"Invalid bundle {name} entry for {lid}: {x!r}")
        return tuple(val)
    compat = _str_list("compatibility")
    roles = _str_list("consumer_roles")
    aliases = _str_list("aliases")
    raw_members = entry["members"]
    if not isinstance(raw_members, list):
        raise ValueError(f"Project asset bundle members must be a list for {lid}")
    if not raw_members and not (kind == "sealed_bundle" and entry["visibility"] == "sealed_audit"):
        raise ValueError(f"Project asset bundle members must be non-empty for {lid} unless sealed restricted identity")
    members = tuple(_parse_bundle_member(m, lid) for m in raw_members)
    member_roles = [m.role for m in members]
    if len(member_roles) != len(set(member_roles)):
        raise ValueError(f"Duplicate project asset bundle member role for {lid}")
    description = entry.get("description", "")
    if not isinstance(description, str):
        raise ValueError(f"Invalid project asset bundle description for {lid}")
    raw_depends = entry.get("depends_on", [])
    if not isinstance(raw_depends, list) or any(not isinstance(x, str) or not _IDENT_RE.fullmatch(x) for x in raw_depends):
        raise ValueError(f"Invalid project bundle depends_on for {lid}")
    return AssetBundle(lid, version, kind, entry["source"].strip(), entry["license"].strip(),
                       entry["visibility"].strip(), entry["lifecycle_status"].strip(), compat, roles,
                       aliases, description, tuple(raw_depends), members)


@dataclass(frozen=True)
class AssetManifest:
    schema_version: int
    registry_id: str
    registry_version: str
    description: str
    entries: tuple[AssetRef, ...]
    manifest_sha256: str
    source_path: Path | None = None
    canonical_by_id: Mapping[str, AssetRef] = field(default_factory=dict)
    alias_map: Mapping[str, AssetRef] = field(default_factory=dict)
    role_map: Mapping[str, AssetRef] = field(default_factory=dict)
    versions_by_id: Mapping[str, tuple[AssetRef, ...]] = field(default_factory=dict)
    version_map: Mapping[tuple[str, str], AssetRef] = field(default_factory=dict)
    bundles: tuple[AssetBundle, ...] = ()
    bundle_by_id: Mapping[str, AssetBundle] = field(default_factory=dict)
    bundle_alias_map: Mapping[str, AssetBundle] = field(default_factory=dict)
    bundle_role_map: Mapping[str, AssetBundle] = field(default_factory=dict)
    bundle_versions_by_id: Mapping[str, tuple[AssetBundle, ...]] = field(default_factory=dict)
    bundle_version_map: Mapping[tuple[str, str], AssetBundle] = field(default_factory=dict)

    def identity(self):
        return {"schema_version": self.schema_version, "registry_id": self.registry_id,
                "registry_version": self.registry_version, "manifest_sha256": self.manifest_sha256,
                "entry_count": len(self.entries), "bundle_count": len(self.bundles)}

    @classmethod
    def from_file(cls, manifest_path, *, expected_sha256=None):
        path = Path(manifest_path)
        if not path.is_file() or _is_link_like(path):
            raise ValueError(f"Project asset registry is missing or link-like: {path}")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"Project asset registry identity changed: {digest} != {expected_sha256}")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid project asset registry JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError("Project asset registry must be a JSON object")
        for bad in _FORBIDDEN_REGISTRY_ROOT_KEYS:
            if bad in doc:
                raise ValueError(f"Project asset registry must not declare trusted root {bad!r}")
        if doc.get("schema_version") != PROJECT_ASSET_REGISTRY_SCHEMA_VERSION:
            raise ValueError("Project asset registry schema_version mismatch")
        if doc.get("registry_id") != PROJECT_ASSET_REGISTRY_ID:
            raise ValueError(f"Project asset registry id mismatch: {doc.get('registry_id')!r}")
        if doc.get("registry_version") != PROJECT_ASSET_REGISTRY_VERSION:
            raise ValueError(f"Project asset registry version mismatch: {doc.get('registry_version')!r}")
        raw_entries = doc.get("assets")
        if not isinstance(raw_entries, list):
            raise ValueError("Project asset registry assets must be a list")
        raw_bundles = doc.get("bundles", [])
        if not isinstance(raw_bundles, list):
            raise ValueError("Project asset registry bundles must be a list")
        if not raw_entries and not raw_bundles:
            raise ValueError("Project asset registry must not be empty")
        entries = tuple(_parse_asset_ref(e) for e in raw_entries)
        bundles = tuple(_parse_bundle(e) for e in raw_bundles)
        versions, version_map = {}, {}
        for ref in entries:
            key = (ref.logical_id, ref.version)
            if key in version_map:
                raise ValueError(f"Duplicate project asset logical_id/version: {ref.logical_id!r}@{ref.version!r}")
            version_map[key] = ref
            versions.setdefault(ref.logical_id, []).append(ref)
        versions = {lid: tuple(refs) for lid, refs in versions.items()}
        bundle_versions, bundle_version_map = {}, {}
        for bundle in bundles:
            key = (bundle.logical_id, bundle.version)
            if key in bundle_version_map or bundle.logical_id in versions:
                raise ValueError(f"Duplicate or conflicting project bundle logical_id/version: {bundle.logical_id!r}@{bundle.version!r}")
            bundle_version_map[key] = bundle
            bundle_versions.setdefault(bundle.logical_id, []).append(bundle)
        bundle_versions = {lid: tuple(items) for lid, items in bundle_versions.items()}
        all_ids = set(versions) | set(bundle_versions)
        canonical, aliases, roles = {}, {}, {}
        for lid, refs in versions.items():
            if len(refs) == 1:
                canonical[lid] = refs[0]
        bundle_by_id, bundle_aliases, bundle_roles = {}, {}, {}
        for lid, items in bundle_versions.items():
            if len(items) == 1:
                bundle_by_id[lid] = items[0]
        for ref in entries:
            for alias in ref.aliases:
                if alias in all_ids or alias in aliases or alias in bundle_aliases:
                    raise ValueError(f"Conflicting project asset alias: {alias!r}")
                aliases[alias] = ref
            for role in ref.consumer_roles:
                if role in roles or role in bundle_roles:
                    raise ValueError(f"Duplicate project asset consumer_role: {role!r}")
                roles[role] = ref
        for bundle in bundles:
            for alias in bundle.aliases:
                if alias in all_ids or alias in aliases or alias in bundle_aliases:
                    raise ValueError(f"Conflicting project bundle alias: {alias!r}")
                bundle_aliases[alias] = bundle
            for dep in bundle.depends_on:
                if dep == bundle.logical_id or (dep not in bundle_versions and dep not in versions):
                    raise ValueError(f"Project bundle {bundle.logical_id} has unknown or self dependency {dep!r}")
            for role in bundle.consumer_roles:
                if role in roles or role in bundle_roles:
                    raise ValueError(f"Duplicate project consumer_role: {role!r}")
                bundle_roles[role] = bundle
            for member in bundle.members:
                if member.asset_id is not None:
                    if member.asset_id not in versions:
                        raise ValueError(
                            f"Project bundle {bundle.logical_id} references unknown asset_id {member.asset_id!r}")
                    if member.asset_version is not None:
                        ref = version_map.get((member.asset_id, member.asset_version))
                        if ref is None:
                            raise ValueError(
                                f"Project bundle {bundle.logical_id} references unknown asset version {member.asset_id!r}@{member.asset_version!r}")
                    else:
                        refs = versions[member.asset_id]
                        if len(refs) != 1:
                            raise ValueError(
                                f"Project bundle {bundle.logical_id} must pin asset_version for multi-version asset {member.asset_id!r}")
                        ref = refs[0]
                    if member.sha256 is not None and member.sha256 != ref.sha256:
                        raise ValueError(f"Project bundle {bundle.logical_id} member {member.role!r} sha256 conflicts with asset {ref.logical_id!r}")
                    if member.bytes is not None and member.bytes != ref.bytes:
                        raise ValueError(f"Project bundle {bundle.logical_id} member {member.role!r} bytes conflicts with asset {ref.logical_id!r}")
        return cls(
            schema_version=doc["schema_version"], registry_id=doc["registry_id"],
            registry_version=doc["registry_version"], description=str(doc.get("description", "")),
            entries=entries, manifest_sha256=digest, source_path=path.resolve(),
            canonical_by_id=canonical, alias_map=aliases, role_map=roles,
            versions_by_id=versions, version_map=version_map,
            bundles=bundles, bundle_by_id=bundle_by_id, bundle_alias_map=bundle_aliases,
            bundle_role_map=bundle_roles, bundle_versions_by_id=bundle_versions,
            bundle_version_map=bundle_version_map)



class AssetResolver:
    """Fail-closed project-internal asset resolver with lazy task validation and bundles."""

    def __init__(self, manifest, context, *, verify_content=True, access_policy="runtime_inference"):
        if not isinstance(manifest, AssetManifest) or not isinstance(context, ProjectContext):
            raise ValueError("AssetResolver requires AssetManifest and ProjectContext")
        if access_policy not in TASK_ACCESS_POLICIES:
            raise ValueError(f"Unknown project asset access policy: {access_policy!r}")
        self.manifest = manifest
        self.context = context
        self.verify_content = bool(verify_content)
        self._access_policy = access_policy
        self._policy = TASK_ACCESS_POLICIES[access_policy]
        self._states = {(ref.logical_id, ref.version): "declared" for ref in manifest.entries}
        self._verified = {}
        self._bundle_states = {(b.logical_id, b.version): "declared" for b in manifest.bundles}
        self._bundle_verified = {}
        self._access = []
        self._bundle_access = []

    @classmethod
    def from_registry_file(cls, registry_path, *, project_root, source_root=None, asset_root=None,
                           run_root=None, expected_registry_sha256=None, verify_content=True,
                           access_policy="runtime_inference"):
        context = resolve_project_context(project_root, source_root=source_root, asset_root=asset_root, run_root=run_root)
        raw = Path(registry_path).expanduser()
        if not raw.is_absolute():
            raw = context.source_root / raw
        try:
            rel = raw.resolve(strict=False).relative_to(context.project_root)
        except ValueError as exc:
            raise ValueError(f"Project asset registry must be inside ProjectRoot: {raw}") from exc
        if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError(f"Invalid project asset registry path: {raw}")
        registry = _resolve_beneath(context.project_root, rel.as_posix(), must_exist=True,
                                    expect_file=True, label="Project asset registry")
        manifest = AssetManifest.from_file(registry, expected_sha256=expected_registry_sha256)
        return cls(manifest, context, verify_content=verify_content, access_policy=access_policy)

    @property
    def access_policy(self):
        return self._access_policy

    def _require_audit(self):
        if self.access_policy != "asset_audit":
            raise ValueError("Access denied: unregistered members and bulk metadata require asset_audit")

    def _check_member_path(self, path, *, policy=None, policy_name=None):
        # Inline and alias paths can also name a registered asset.
        for ref in self.manifest.entries:
            if path.casefold() in {p.casefold() for p in (ref.relative_path, *ref.legacy_relative_paths)}:
                self._check_access(ref, policy=policy, policy_name=policy_name)
        for owner in self.manifest.bundles:
            for member in owner.members:
                if member.relative_path and member.relative_path.casefold() == path.casefold():
                    self._check_access(owner, policy=policy, policy_name=policy_name)
                    if member.asset_id:
                        ref, _ = self._lookup_asset_ref(member.asset_id, member.asset_version)
                        self._check_access(ref, policy=policy, policy_name=policy_name)

    def _check_access(self, entry, *, policy=None, policy_name=None):
        policy = policy or self._policy
        policy_name = policy_name or self.access_policy
        if isinstance(entry, AssetRef):
            kind, allowed, label = entry.asset_kind, policy["allowed_kinds"], "asset"
            if (policy_name == "candidate_replay"
                    and entry.logical_id not in {"geometry_weights", "expanded_weights", "control_weights",
                                                 "upper_encoder", "lower_encoder", "smplx_neutral_template",
                                                 "chair_cad", "chair_cad_mesh",
                                                 "furniture.legacy_hard_chair.collision_regions"}):
                raise ValueError("Access denied outside research candidate scope")
        elif isinstance(entry, AssetBundle):
            kind, allowed, label = entry.bundle_kind, policy["allowed_bundle_kinds"], "bundle"
        else:
            raise ValueError("Unsupported asset registry entry for access check")
        if (entry.visibility == "sealed_audit" or entry.lifecycle_status == "sealed_evidence"
                or kind in {"sealed_evidence", "sealed_bundle"}
                or (entry.visibility == "scoring_sealed" and policy_name != "scoring")):
            if isinstance(entry, AssetRef) or entry.members or policy_name != "asset_audit":
                raise ValueError(f"Access denied for sealed {label} {entry.logical_id}")
        if isinstance(entry, AssetRef):
            # Check the containing bundle even on a direct ID, role or cached lookup.
            paths = {p.casefold() for p in (entry.relative_path, *entry.legacy_relative_paths)}
            for owner in self.manifest.bundles:
                if any((m.asset_id == entry.logical_id and m.asset_version in (None, entry.version))
                       or (m.relative_path and m.relative_path.casefold() in paths)
                       for m in owner.members):
                    self._check_access(owner, policy=policy, policy_name=policy_name)
        if kind not in allowed:
            raise ValueError(f"Access denied for project {label} {entry.logical_id}@{entry.version} under policy {policy_name}: kind {kind!r}")
        if entry.visibility not in policy["allowed_visibility"]:
            raise ValueError(f"Access denied for project {label} {entry.logical_id}@{entry.version} under policy {policy_name}: visibility {entry.visibility!r}")
        if entry.license not in policy["allowed_license"]:
            raise ValueError(f"Access denied for project {label} {entry.logical_id}@{entry.version} under policy {policy_name}: license {entry.license!r}")
        if entry.lifecycle_status not in policy["allowed_lifecycle"]:
            raise ValueError(f"Access denied for project {label} {entry.logical_id}@{entry.version} under policy {policy_name}: lifecycle {entry.lifecycle_status!r}")

    def _ensure_asset_path(self, ref):
        key = (ref.logical_id, ref.version)
        try:
            path = _resolve_beneath(self.context.asset_root, ref.relative_path, must_exist=True,
                                    expect_file=True, label=f"Project asset {ref.logical_id}@{ref.version}")
        except ValueError as exc:
            self._states[key] = "path_failed"
            self._verified.pop(key, None)
            raise ValueError(f"Project asset unavailable: {ref.logical_id}: {exc}") from exc
        size = path.stat().st_size
        if size != ref.bytes:
            self._states[key] = "size_mismatch"
            self._verified.pop(key, None)
            raise ValueError(f"Project asset byte size mismatch: {ref.logical_id} {size} != {ref.bytes}")
        if self._states[key] != "content_verified":
            self._states[key] = "path_checked"
        return path

    def _verify_asset_content(self, ref):
        path = self._ensure_asset_path(ref)
        key = (ref.logical_id, ref.version)
        if self._states[key] == "content_verified":
            return path, self._verified[key]["sha256"]
        actual = _sha256(path)
        if actual != ref.sha256:
            self._states[key] = "content_mismatch"
            self._verified.pop(key, None)
            raise ValueError(f"Project asset identity mismatch: {ref.logical_id} {actual} != {ref.sha256}")
        self._states[key] = "content_verified"
        self._verified[key] = {
            "logical_id": ref.logical_id, "version": ref.version, "asset_kind": ref.asset_kind,
            "relative_path": ref.relative_path, "sha256": actual, "bytes": ref.bytes,
            "resolved_path": str(path), "content_verified": True, "verification_state": "content_verified",
        }
        return path, actual

    def _lookup_asset_ref(self, asset_id, version=None):
        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError(f"Invalid project asset id/alias: {asset_id!r}")
        if asset_id in self.manifest.versions_by_id:
            refs = self.manifest.versions_by_id[asset_id]
            if version is None:
                if len(refs) != 1:
                    available = sorted(ref.version for ref in refs)
                    raise ValueError(f"Project asset version is required for {asset_id!r}; available versions: {available}")
                return refs[0], "logical_id"
            ref = self.manifest.version_map.get((asset_id, str(version)))
            if ref is None:
                available = sorted(item.version for item in refs)
                raise ValueError(f"Project asset version conflict for {asset_id!r}: requested {version!r} not in {available}")
            return ref, "logical_id+version"
        if asset_id in self.manifest.alias_map:
            ref = self.manifest.alias_map[asset_id]
            if version is not None and str(version) != ref.version:
                raise ValueError(f"Project asset version conflict for alias {asset_id!r}: requested {version!r} != {ref.version!r}")
            return ref, "alias"
        raise ValueError(f"Unknown project asset id/alias (no automatic search or fallback): {asset_id!r}")

    def _record_asset(self, ref, requested_id, matched_by, *, role=None, bundle_id=None,
                      bundle_member_role=None, actual_sha=None, state=None):
        self._access.append({
            "logical_id": ref.logical_id, "version": ref.version, "asset_kind": ref.asset_kind,
            "relative_path": ref.relative_path, "declared_sha256": ref.sha256,
            "sha256": actual_sha if state == "content_verified" else None, "bytes": ref.bytes,
            "requested_id": requested_id, "matched_by": matched_by, "role": role,
            "bundle_id": bundle_id, "bundle_member_role": bundle_member_role,
            "resolution_source": "bundle_member" if bundle_id is not None else "registry_asset",
            "resolved_path": str(self._declared_path(ref)),
            "content_verified": state == "content_verified", "verification_state": state,
        })

    def manifest_version_path(self, ref):
        if self.manifest.version_map.get((ref.logical_id, ref.version)) != ref:
            raise ValueError("Access denied for unregistered reference")
        self._check_access(ref)
        return self._declared_path(ref)

    def _declared_path(self, ref):
        return _resolve_beneath(self.context.asset_root, ref.relative_path, must_exist=False,
                                expect_file=False, label=f"Project asset {ref.logical_id}@{ref.version}")

    def _resolve_ref_impl(self, ref, requested_id, matched_by, *, expected_kind=None, role=None,
                          verify_content=None, policy=None, policy_name=None, bundle_id=None,
                          bundle_member_role=None):
        if expected_kind is not None and ref.asset_kind != expected_kind:
            raise ValueError(f"Project asset kind mismatch for {ref.logical_id}: expected {expected_kind!r}, got {ref.asset_kind!r}")
        self._check_access(ref, policy=policy, policy_name=policy_name)
        do_verify = self.verify_content if verify_content is None else bool(verify_content)
        if do_verify:
            path, actual = self._verify_asset_content(ref)
        else:
            path = self._ensure_asset_path(ref)
            actual = None
        key = (ref.logical_id, ref.version)
        state = self._states[key]
        self._record_asset(ref, requested_id, matched_by, role=role, bundle_id=bundle_id,
                           bundle_member_role=bundle_member_role, actual_sha=actual, state=state)
        return ResolvedAsset(ref, path, self.context.asset_root,
                             self.context.project_identity["digest"], self.manifest.manifest_sha256,
                             matched_by, requested_id, content_verified=state == "content_verified",
                             verification_state=state,
                             resolution_source="bundle_member" if bundle_id is not None else "registry_asset")

    def resolve(self, asset_id, *, version=None, expected_kind=None, consumer_role=None, verify_content=None):
        ref, matched = self._lookup_asset_ref(asset_id, version)
        if consumer_role is not None and consumer_role not in ref.consumer_roles:
            raise ValueError(f"Project asset {asset_id!r} does not declare consumer role {consumer_role!r}")
        return self._resolve_ref_impl(ref, asset_id, matched, expected_kind=expected_kind,
                                      verify_content=verify_content)

    def resolve_role(self, role, *, expected_kind=None, verify_content=None):
        if role not in self.manifest.role_map:
            raise ValueError(f"Unknown project asset consumer role: {role!r}")
        ref = self.manifest.role_map[role]
        return self._resolve_ref_impl(ref, role, "role", expected_kind=expected_kind, role=role,
                                      verify_content=verify_content)

    def validate_roles(self, roles, *, expected_kind=None):
        if not isinstance(roles, (list, tuple, set)) or not roles:
            raise ValueError("validate_roles requires a non-empty role collection")
        resolved = []
        for role in roles:
            resolved.append(self.resolve_role(role, expected_kind=expected_kind, verify_content=True))
        return resolved

    def validate_assets(self, asset_ids):
        if not isinstance(asset_ids, (list, tuple, set)) or not asset_ids:
            raise ValueError("validate_assets requires a non-empty asset id collection")
        return [self.resolve(asset_id, verify_content=True) for asset_id in asset_ids]

    def role_id(self, role):
        if role not in self.manifest.role_map:
            raise ValueError(f"Unknown project asset consumer role: {role!r}")
        return self.manifest.role_map[role].logical_id

    def role_version(self, role):
        if role not in self.manifest.role_map:
            raise ValueError(f"Unknown project asset consumer role: {role!r}")
        return self.manifest.role_map[role].version

    def role_digest(self, role):
        resolved = self.resolve_role(role, verify_content=True)
        key = (resolved.ref.logical_id, resolved.ref.version)
        if not resolved.content_verified or key not in self._verified:
            raise ValueError(f"Project asset role content is not verified: {role!r}")
        return self._verified[key]["sha256"]

    def path(self, asset_id, version=None, *, expected_kind=None, require_verified=True):
        resolved = self.resolve(asset_id, version=version, expected_kind=expected_kind,
                                verify_content=True if require_verified else None)
        if require_verified:
            resolved.require_content_verified()
        return resolved.path

    def digest(self, asset_id, version=None):
        resolved = self.resolve(asset_id, version=version, verify_content=True)
        resolved.require_content_verified()
        return self._verified[(resolved.ref.logical_id, resolved.ref.version)]["sha256"]

    def read_json(self, asset_id, version=None):
        return json.loads(self.path(asset_id, version=version).read_text(encoding="utf-8"))

    def path_role(self, role, *, expected_kind=None):
        return self.resolve_role(role, expected_kind=expected_kind, verify_content=True).require_content_verified().path

    def read_json_role(self, role, *, expected_kind=None):
        return json.loads(self.path_role(role, expected_kind=expected_kind).read_text(encoding="utf-8"))

    def _lookup_bundle(self, bundle_id, version=None):
        if not isinstance(bundle_id, str) or not bundle_id:
            raise ValueError(f"Invalid project bundle id/alias: {bundle_id!r}")
        if bundle_id in self.manifest.bundle_versions_by_id:
            bundles = self.manifest.bundle_versions_by_id[bundle_id]
            if version is None:
                if len(bundles) != 1:
                    available = sorted(b.version for b in bundles)
                    raise ValueError(f"Project bundle version is required for {bundle_id!r}; available versions: {available}")
                return bundles[0], "logical_id"
            bundle = self.manifest.bundle_version_map.get((bundle_id, str(version)))
            if bundle is None:
                available = sorted(b.version for b in bundles)
                raise ValueError(f"Project bundle version conflict for {bundle_id!r}: requested {version!r} not in {available}")
            return bundle, "logical_id+version"
        if bundle_id in self.manifest.bundle_alias_map:
            bundle = self.manifest.bundle_alias_map[bundle_id]
            if version is not None and str(version) != bundle.version:
                raise ValueError(f"Project bundle version conflict for alias {bundle_id!r}: requested {version!r} != {bundle.version!r}")
            return bundle, "alias"
        raise ValueError(f"Unknown project bundle id/alias (no automatic search or fallback): {bundle_id!r}")

    def _verify_bundle_file(self, relative_path, expected_sha, expected_bytes, label, *, verify_content):
        try:
            path = _resolve_beneath(self.context.asset_root, relative_path, must_exist=True,
                                    expect_file=True, label=label)
        except ValueError as exc:
            raise ValueError(f"{label} unavailable: {exc}") from exc
        size = path.stat().st_size
        if size != expected_bytes:
            raise ValueError(f"{label} byte size mismatch: {size} != {expected_bytes}")
        actual = expected_sha
        if verify_content:
            actual = _sha256(path)
            if actual != expected_sha:
                raise ValueError(f"{label} identity mismatch: {actual} != {expected_sha}")
        return path, actual, size

    def _resolve_bundle_impl(self, bundle, requested_id, matched_by, *, expected_kind=None, role=None,
                             verify_content=None, policy=None, policy_name=None):
        if expected_kind is not None and bundle.bundle_kind != expected_kind:
            raise ValueError(f"Project bundle kind mismatch for {bundle.logical_id}: expected {expected_kind!r}, got {bundle.bundle_kind!r}")
        self._check_access(bundle, policy=policy, policy_name=policy_name)
        do_verify = self.verify_content if verify_content is None else bool(verify_content)
        resolved_members = []
        member_digest_payload = []
        for member in bundle.members:
            if member.relative_path:
                self._check_member_path(member.relative_path, policy=policy, policy_name=policy_name)
        all_verified = bool(bundle.members)
        for member in bundle.members:
            label = f"Project bundle {bundle.logical_id}@{bundle.version} member {member.role}"
            asset_ref = None
            if member.asset_id is not None:
                asset_version = member.asset_version
                if asset_version is None:
                    refs = self.manifest.versions_by_id.get(member.asset_id)
                    if not refs or len(refs) != 1:
                        raise ValueError(f"{label} requires explicit asset_version or unknown asset {member.asset_id!r}")
                    asset_ref = refs[0]
                else:
                    asset_ref = self.manifest.version_map.get((member.asset_id, asset_version))
                    if asset_ref is None:
                        raise ValueError(f"{label} references unknown asset {member.asset_id}@{asset_version}")
                self._check_access(asset_ref, policy=policy, policy_name=policy_name)
                if member.sha256 is not None and member.sha256 != asset_ref.sha256:
                    raise ValueError(f"{label} sha256 conflicts with referenced asset")
                if member.bytes is not None and member.bytes != asset_ref.bytes:
                    raise ValueError(f"{label} bytes conflicts with referenced asset")
                if do_verify:
                    canonical_path, actual = self._verify_asset_content(asset_ref)
                else:
                    canonical_path = self._ensure_asset_path(asset_ref)
                    actual = None
                asset_state = self._states[(asset_ref.logical_id, asset_ref.version)]
                self._record_asset(asset_ref, f"{bundle.logical_id}:{member.role}", "bundle_member",
                                   bundle_id=bundle.logical_id, bundle_member_role=member.role,
                                   actual_sha=actual, state=asset_state)
                relative_path = asset_ref.relative_path
                path = canonical_path
                member_sha = actual if do_verify else (asset_ref.sha256 if asset_state == "content_verified" else None)
                member_bytes = asset_ref.bytes
                member_verified = asset_state == "content_verified"
                state = "content_verified" if member_verified else "path_checked"
                path_for_member = path
                resolved_members.append(ResolvedBundleMember(
                    member.role, member, path_for_member, relative_path, asset_ref.sha256,
                    asset_ref.bytes, asset_ref, content_verified=member_verified,
                    verification_state=state, resolution_source="bundle_member"))
                member_digest_payload.append({
                    "role": member.role, "required": member.required, "asset_id": asset_ref.logical_id,
                    "asset_version": asset_ref.version, "relative_path": relative_path,
                    "sha256": asset_ref.sha256, "bytes": asset_ref.bytes,
                })
                all_verified = all_verified and member_verified
            else:
                if do_verify:
                    path, actual, size = self._verify_bundle_file(
                        member.relative_path, member.sha256, member.bytes, label, verify_content=True)
                    member_verified, member_sha = True, actual
                else:
                    path, _, size = self._verify_bundle_file(
                        member.relative_path, member.sha256, member.bytes, label, verify_content=False)
                    member_verified, member_sha = False, None
                relative_path = member.relative_path
                resolved_members.append(ResolvedBundleMember(
                    member.role, member, path, relative_path, member.sha256, size, None,
                    content_verified=member_verified,
                    verification_state="content_verified" if member_verified else "path_checked",
                    resolution_source="bundle_member"))
                member_digest_payload.append({
                    "role": member.role, "required": member.required, "relative_path": relative_path,
                    "sha256": member.sha256, "bytes": member.bytes,
                })
                all_verified = all_verified and member_verified
        payload = {
            "logical_id": bundle.logical_id, "version": bundle.version, "bundle_kind": bundle.bundle_kind,
            "members": sorted(member_digest_payload, key=lambda x: (x["role"], x.get("relative_path", ""), x.get("sha256", ""))),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if not bundle.members:
            state = "restricted_identity_only"
        else:
            state = "content_verified" if all_verified else "path_checked"
        self._bundle_states[(bundle.logical_id, bundle.version)] = state
        if all_verified:
            self._bundle_verified[(bundle.logical_id, bundle.version)] = {
                "logical_id": bundle.logical_id, "version": bundle.version, "bundle_kind": bundle.bundle_kind,
                "digest": digest, "member_count": len(resolved_members),
                "content_verified": True, "verification_state": state,
                "members": [{"role": m.role, "relative_path": m.relative_path, "sha256": m.sha256,
                             "bytes": m.bytes, "asset_id": m.asset_ref.logical_id if m.asset_ref else None,
                             "content_verified": m.content_verified,
                             "resolution_source": "bundle_member"} for m in resolved_members],
            }
        else:
            self._bundle_verified.pop((bundle.logical_id, bundle.version), None)
        self._bundle_access.append({
            "bundle_id": bundle.logical_id, "version": bundle.version, "bundle_kind": bundle.bundle_kind,
            "requested_id": requested_id, "matched_by": matched_by, "role": role,
            "digest": digest, "content_verified": all_verified, "verification_state": state,
            "member_count": len(resolved_members),
            "members": [{"role": m.role, "relative_path": m.relative_path, "sha256": m.sha256,
                         "bytes": m.bytes, "asset_id": m.asset_ref.logical_id if m.asset_ref else None,
                         "resolution_source": "bundle_member"} for m in resolved_members],
        })
        return ResolvedBundle(bundle, tuple(resolved_members), digest, self.context.asset_root,
                              self.context.project_identity["digest"], self.manifest.manifest_sha256,
                              matched_by, requested_id, content_verified=all_verified)

    def resolve_bundle(self, bundle_id, *, version=None, expected_kind=None, consumer_role=None,
                       verify_content=None):
        bundle, matched = self._lookup_bundle(bundle_id, version)
        if consumer_role is not None and consumer_role not in bundle.consumer_roles:
            raise ValueError(f"Project bundle {bundle_id!r} does not declare consumer role {consumer_role!r}")
        return self._resolve_bundle_impl(bundle, bundle_id, matched, expected_kind=expected_kind,
                                         verify_content=verify_content)

    def resolve_bundle_role(self, role, *, expected_kind=None, verify_content=True):
        if role not in self.manifest.bundle_role_map:
            raise ValueError(f"Unknown project bundle consumer role: {role!r}")
        bundle = self.manifest.bundle_role_map[role]
        return self._resolve_bundle_impl(bundle, role, "bundle_role", expected_kind=expected_kind,
                                         role=role, verify_content=verify_content)

    def validate_bundles(self, bundle_ids):
        if not isinstance(bundle_ids, (list, tuple, set)) or not bundle_ids:
            raise ValueError("validate_bundles requires a non-empty bundle id collection")
        return [self.resolve_bundle(bundle_id, verify_content=True) for bundle_id in bundle_ids]

    def validate_bundle_roles(self, roles):
        if not isinstance(roles, (list, tuple, set)) or not roles:
            raise ValueError("validate_bundle_roles requires a non-empty role collection")
        return [self.resolve_bundle_role(role, verify_content=True) for role in roles]

    def bundle_role_id(self, role):
        if role not in self.manifest.bundle_role_map:
            raise ValueError(f"Unknown project bundle consumer role: {role!r}")
        return self.manifest.bundle_role_map[role].logical_id

    def bundle_role_version(self, role):
        if role not in self.manifest.bundle_role_map:
            raise ValueError(f"Unknown project bundle consumer role: {role!r}")
        return self.manifest.bundle_role_map[role].version

    def bundle_role_digest(self, role):
        resolved = self.resolve_bundle_role(role, verify_content=True)
        if not resolved.content_verified:
            raise ValueError(f"Project bundle role content is not verified: {role!r}")
        return resolved.digest

    def asset_states(self):
        out = []
        for ref in sorted(self.manifest.entries, key=lambda item: (item.logical_id, item.version)):
            key = (ref.logical_id, ref.version)
            state = self._states.get(key, "declared")
            verified = self._verified.get(key)
            out.append({
                "logical_id": ref.logical_id, "version": ref.version, "asset_kind": ref.asset_kind,
                "relative_path": ref.relative_path, "declared_sha256": ref.sha256,
                "declared_bytes": ref.bytes, "verification_state": state,
                "content_verified": state == "content_verified",
                "actual_sha256": verified["sha256"] if verified else None,
                "visibility": ref.visibility, "license": ref.license, "lifecycle_status": ref.lifecycle_status,
            })
        return out

    def bundle_states(self):
        out = []
        for bundle in sorted(self.manifest.bundles, key=lambda item: (item.logical_id, item.version)):
            key = (bundle.logical_id, bundle.version)
            state = self._bundle_states.get(key, "declared")
            verified = self._bundle_verified.get(key)
            out.append({
                "logical_id": bundle.logical_id, "version": bundle.version, "bundle_kind": bundle.bundle_kind,
                "verification_state": state, "content_verified": state == "content_verified",
                "digest": verified["digest"] if verified else None,
                "member_count": len(bundle.members),
                "visibility": bundle.visibility, "license": bundle.license,
                "lifecycle_status": bundle.lifecycle_status,
            })
        return out

    def verified_assets(self):
        return [dict(item) for item in self._verified.values()]

    def verified_bundles(self):
        return [dict(item) for item in self._bundle_verified.values() if item.get("content_verified")]

    def access_records(self):
        merged, order = {}, []
        for item in self._access:
            key = (item["logical_id"], item["version"])
            if key not in merged:
                merged[key] = {
                    key_name: item[key_name] for key_name in (
                        "logical_id", "version", "asset_kind", "relative_path", "declared_sha256",
                        "sha256", "bytes", "resolved_path", "content_verified", "verification_state")
                }
                merged[key].update({"roles": [], "requested_ids": [], "matched_by": [],
                                    "resolution_sources": [], "bundle_ids": [], "bundle_member_roles": []})
                order.append(key)
            entry = merged[key]
            entry["content_verified"] = entry["content_verified"] or item["content_verified"]
            if entry["content_verified"]:
                entry["sha256"] = item["sha256"]
                entry["verification_state"] = "content_verified"
            elif item["verification_state"] != "declared":
                entry["verification_state"] = item["verification_state"]
            for key_name, value in (
                ("roles", item.get("role")), ("requested_ids", item.get("requested_id")),
                ("matched_by", item.get("matched_by")), ("resolution_sources", item.get("resolution_source")),
                ("bundle_ids", item.get("bundle_id")), ("bundle_member_roles", item.get("bundle_member_role"))):
                if value and value not in entry[key_name]:
                    entry[key_name].append(value)
        return [merged[key] for key in order]

    def bundle_access_records(self):
        merged, order = {}, []
        for item in self._bundle_access:
            key = (item["bundle_id"], item["version"])
            if key not in merged:
                merged[key] = {key_name: item[key_name] for key_name in (
                    "bundle_id", "version", "bundle_kind", "digest", "content_verified",
                    "verification_state", "member_count")}
                merged[key].update({"roles": [], "requested_ids": [], "matched_by": [], "members": item["members"]})
                order.append(key)
            entry = merged[key]
            entry["content_verified"] = entry["content_verified"] or item["content_verified"]
            if entry["content_verified"]:
                entry["verification_state"] = "content_verified"
            for key_name, value in (("roles", item.get("role")), ("requested_ids", item.get("requested_id")),
                                    ("matched_by", item.get("matched_by"))):
                if value and value not in entry[key_name]:
                    entry[key_name].append(value)
        return [merged[key] for key in order]

    def _sealed_metadata_tokens(self):
        tokens = set()
        for bundle in self.manifest.bundles:
            if bundle.visibility in ("sealed_audit", "scoring_sealed") or bundle.bundle_kind == "sealed_bundle":
                tokens.add(bundle.logical_id)
                stem = bundle.logical_id[:-7] if bundle.logical_id.endswith(".sealed") else bundle.logical_id
                tokens.add(stem)
                tokens.add(stem.split(".")[-1])
        return {t for t in tokens if t and t not in {"sealed", "bundle"}}

    def _metadata_is_sealed(self, *values):
        tokens = self._sealed_metadata_tokens()
        text = " ".join(str(v).lower() for v in values if v is not None)
        return any(t.lower() in text for t in tokens)

    def _resolve_metadata_file(self, path, label):
        raw = Path(path).expanduser()
        if not raw.is_absolute():
            raw = self.context.project_root / raw
        try:
            rel = raw.relative_to(self.context.project_root)
        except ValueError as exc:
            raise ValueError(f"{label} must be inside ProjectRoot: {raw}") from exc
        if not rel.parts or any(part in ("", ".", "..") for part in rel.parts):
            raise ValueError(f"Invalid {label}: {raw}")
        self._check_member_path(rel.as_posix())
        return _resolve_beneath(self.context.project_root, rel.as_posix(), must_exist=True,
                                expect_file=True, label=label)

    def _metadata_reference_index(self):
        index = {}
        for ref in self.manifest.entries:
            index[ref.relative_path] = (ref, "registry_asset")
            for legacy in ref.legacy_relative_paths:
                index.setdefault(legacy, (ref, "registry_asset"))
        for bundle in self.manifest.bundles:
            for member in bundle.members:
                if member.asset_id is None or member.relative_path is None:
                    continue
                ref = None
                if member.asset_version is not None:
                    ref = self.manifest.version_map.get((member.asset_id, member.asset_version))
                else:
                    refs = self.manifest.versions_by_id.get(member.asset_id, ())
                    if len(refs) == 1:
                        ref = refs[0]
                if ref is not None:
                    index.setdefault(member.relative_path, (ref, "bundle_member"))
        return index

    def resolve_legacy_reference(self, relative_reference, *, legacy_base="model", verify_content=True):
        """Resolve a historical business/catalogue relative reference through the unified registry.

        Business metadata remains unchanged; historical model-relative references resolve to the
        canonical registered entity (registry_asset/bundle_member) or, for assets never migrated,
        to the unchanged legacy path. Absolute provenance paths are rejected here and must be
        classified as historical provenance, not read as runtime members.
        """
        if not isinstance(relative_reference, str) or not relative_reference.strip():
            raise ValueError("Historical business member reference must be a non-empty relative string")
        ref_text = relative_reference.strip().replace("\\", "/")
        if Path(ref_text).is_absolute() or ":" in ref_text:
            raise ValueError(f"Absolute historical provenance is not a business member reference: {relative_reference!r}")
        rel_path = PurePosixPath(ref_text)
        if any(part in ("", ".", "..") for part in rel_path.parts):
            raise ValueError(f"Invalid historical business member reference: {relative_reference!r}")
        candidates = []
        if rel_path.parts[0] not in {"assets", "model", "outputs", "research"}:
            candidates.append((PurePosixPath(legacy_base) / rel_path).as_posix())
        candidates.append(rel_path.as_posix())
        candidates = list(dict.fromkeys(candidates))
        if self._metadata_is_sealed(*candidates):
            raise ValueError(f"Sealed evidence reference cannot be read as business metadata: {relative_reference!r}")
        index = self._metadata_reference_index()
        for candidate in candidates:
            matched = index.get(candidate)
            if matched is None:
                continue
            ref, resolution_source = matched
            self._check_access(ref)
            self._check_member_path(candidate)
            if verify_content:
                path, actual = self._verify_asset_content(ref)
            else:
                path, actual = self._ensure_asset_path(ref), None
            return {
                "status": "resolved", "legacy_reference": relative_reference,
                "resolved_relative_reference": candidate,
                "reference_path_exists_now": (self.context.project_root / candidate).is_file(),
                "resolution_source": resolution_source, "logical_id": ref.logical_id,
                "version": ref.version, "asset_kind": ref.asset_kind,
                "relative_path": ref.relative_path, "path": path,
                "sha256": actual if verify_content else ref.sha256,
                "sha256_verified": bool(verify_content), "bytes": ref.bytes,
            }
        # Unknown legacy classifications cannot grant runtime access.
        self._require_audit()
        for candidate in candidates:
            if not candidate.startswith("model/"):
                continue
            _validate_relative_path(candidate, "Legacy member")
            self._check_member_path(candidate)
            candidate_path = self.context.project_root / candidate
            if not candidate_path.is_file():
                continue
            path = _resolve_beneath(self.context.project_root, candidate, must_exist=True,
                                    expect_file=True, label=f"Legacy metadata reference {relative_reference}")
            size = path.stat().st_size
            actual = _sha256(path) if verify_content else None
            return {
                "status": "resolved", "legacy_reference": relative_reference,
                "resolved_relative_reference": candidate, "reference_path_exists_now": True,
                "resolution_source": "legacy_model_path_unchanged", "logical_id": None,
                "version": None, "asset_kind": None, "relative_path": candidate,
                "path": path, "sha256": actual, "sha256_verified": bool(verify_content), "bytes": size,
            }
        raise ValueError(f"Historical metadata reference cannot be resolved: {relative_reference!r} tried={candidates}")

    def _resolve_metadata_entry(self, entry, *, verify_content=True):
        entry_id = entry.get("id")
        if self._metadata_is_sealed(entry_id):
            return {"id": entry_id, "reference_class": "E_sealed_historical_evidence",
                    "status": "skipped_no_private_read", "members": {}, "historical_provenance": {},
                    "hash_bindings": {}, "file_reads": 0}
        members, provenance, bindings = {}, {}, {}
        for key, value in entry.items():
            if key in BUSINESS_MEMBER_FIELDS and isinstance(value, str) and value:
                resolved = self.resolve_legacy_reference(value, legacy_base="model", verify_content=verify_content)
                if self._metadata_is_sealed(resolved.get("logical_id"), resolved.get("relative_path")):
                    raise ValueError(f"Sealed evidence cannot be resolved as business metadata: {entry_id}")
                hash_field = BUSINESS_HASH_BINDINGS.get(key)
                if hash_field and hash_field in entry:
                    if not verify_content:
                        raise ValueError(f"Hash binding {hash_field} requires verify_content=True for {entry_id}")
                    if entry[hash_field] != resolved["sha256"]:
                        raise ValueError(f"Business metadata hash binding mismatch for {entry_id}.{key}: "
                                         f"{entry[hash_field]} != {resolved['sha256']}")
                    bindings[hash_field] = {"declared": entry[hash_field], "actual": resolved["sha256"],
                                            "match": True, "member_field": key}
                members[key] = resolved
            elif key in HISTORICAL_PROVENANCE_FIELDS or (
                    isinstance(value, str) and Path(value).is_absolute()):
                provenance[key] = value
        sources = sorted({m["resolution_source"] for m in members.values()})
        return {
            "id": entry_id, "reference_class": "B_business_member_relations",
            "status": "resolved", "members": members,
            "historical_provenance": provenance,
            "historical_provenance_fields": sorted(provenance),
            "hash_bindings": bindings, "resolution_sources": sources,
            "file_reads": len(members),
        }

    def resolve_asset_json_members(self, asset_json_path, *, verify_content=True):
        self._require_audit()
        raw = Path(asset_json_path).expanduser()
        if self._metadata_is_sealed(str(raw), raw.name, raw.parent.name if raw.parent else ""):
            return {"status": "skipped_no_private_read", "reference_class": "E_sealed_historical_evidence",
                    "asset_json_path": str(raw), "members": {}, "historical_provenance": {},
                    "historical_provenance_fields": [], "hash_bindings": {}, "file_reads": 0}
        path = self._resolve_metadata_file(asset_json_path, "Business asset.json")
        entry = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entry, dict):
            raise ValueError(f"Business asset.json must be an object: {path}")
        result = self._resolve_metadata_entry(entry, verify_content=verify_content)
        result["asset_json_path"] = str(path.relative_to(self.context.project_root).as_posix())
        result["asset_json_sha256"] = _sha256(path)
        result["classification_responsibilities"] = {
            "A_current_runtime_reference": "unified registry/resolver roles and bundles",
            "B_business_member_relations": "asset.json member fields resolved through unified registry",
            "C_catalogue_compatibility": "legacy model-relative references resolved by metadata adapter",
            "D_historical_provenance": "source/source_pose/original_certificate/etc preserved verbatim, not read as runtime members",
            "E_sealed_historical_evidence": "sealed ids return identity only without private content reads",
        }
        return result

    def resolve_catalogue(self, catalogue_path, *, verify_content=True, excluded_unchanged=True):
        self._require_audit()
        if self._metadata_is_sealed(catalogue_path):
            raise ValueError("Access denied for sealed catalogue")
        path = self._resolve_metadata_file(catalogue_path, "Business catalogue")
        catalogue = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(catalogue, dict):
            raise ValueError(f"Business catalogue must be an object: {path}")
        results = {"character": None, "furniture": [], "interaction_poses": []}
        counts = {"entries": 0, "resolved_member_refs": 0, "resolved_via_registry": 0,
                  "resolved_legacy_unchanged": 0, "legacy_missing_refs_resolved_via_registry": 0,
                  "historical_provenance_fields": 0, "sealed_entries_skipped": 0, "file_reads": 0}
        def consume(kind, entry):
            counts["entries"] += 1
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid catalogue {kind} entry")
            result = self._resolve_metadata_entry(entry, verify_content=verify_content)
            result["reference_class"] = (
                "E_sealed_historical_evidence" if result["status"] == "skipped_no_private_read"
                else "C_catalogue_compatibility")
            counts["resolved_member_refs"] += len(result["members"])
            counts["file_reads"] += result["file_reads"]
            counts["historical_provenance_fields"] += len(result["historical_provenance"])
            if result["status"] == "skipped_no_private_read":
                counts["sealed_entries_skipped"] += 1
            for member in result["members"].values():
                if member["resolution_source"] == "legacy_model_path_unchanged":
                    counts["resolved_legacy_unchanged"] += 1
                else:
                    counts["resolved_via_registry"] += 1
                    if not member["reference_path_exists_now"]:
                        counts["legacy_missing_refs_resolved_via_registry"] += 1
            return result
        character = catalogue.get("character")
        if isinstance(character, dict):
            results["character"] = consume("character", character)
        for key in ("furniture", "interaction_poses"):
            entries = catalogue.get(key, [])
            if not isinstance(entries, list):
                raise ValueError(f"Invalid catalogue section {key}")
            for entry in entries:
                results[key].append(consume(key, entry))
        results["catalogue_path"] = path.relative_to(self.context.project_root).as_posix()
        results["catalogue_sha256"] = _sha256(path)
        results["asset_root"] = catalogue.get("asset_root")
        results["counts"] = counts
        results["classification_responsibilities"] = {
            "A_current_runtime_reference": "unified registry/resolver roles and bundles",
            "B_business_member_relations": "business asset.json fields resolved through unified registry",
            "C_catalogue_compatibility": "catalogue model-relative references resolved through adapter; unmigrated furniture remains readable",
            "D_historical_provenance": "source/source_pose/original_certificate/compiled_case/source_binding preserved, not runtime inputs",
            "E_sealed_historical_evidence": "sealed sofa entries skipped without reading private content",
        }
        return results

    def audit_integrity(self, *, authorized=False, verify_content=True, access_policy="asset_audit"):
        if not authorized:
            raise ValueError("Full project registry integrity audit requires explicit authorization")
        if access_policy not in TASK_ACCESS_POLICIES:
            raise ValueError(f"Unknown project asset access policy: {access_policy!r}")
        policy = TASK_ACCESS_POLICIES[access_policy]
        failures = []
        asset_verified = 0
        bundle_verified = 0
        for ref in self.manifest.entries:
            try:
                self._check_access(ref, policy=policy, policy_name=access_policy)
                if verify_content:
                    self._verify_asset_content(ref)
                else:
                    self._ensure_asset_path(ref)
                if self._states[(ref.logical_id, ref.version)] == "content_verified":
                    asset_verified += 1
            except Exception as exc:
                failures.append({"kind": "asset", "logical_id": ref.logical_id, "version": ref.version,
                                 "state": self._states.get((ref.logical_id, ref.version)),
                                 "error": f"{type(exc).__name__}: {exc}"})
        for bundle in self.manifest.bundles:
            try:
                resolved = self._resolve_bundle_impl(
                    bundle, bundle.logical_id, "audit", verify_content=verify_content,
                    policy=policy, policy_name=access_policy)
                if resolved.content_verified:
                    bundle_verified += 1
            except Exception as exc:
                self._bundle_states[(bundle.logical_id, bundle.version)] = "validation_failed"
                failures.append({"kind": "bundle", "logical_id": bundle.logical_id, "version": bundle.version,
                                 "error": f"{type(exc).__name__}: {exc}"})
        return {
            "status": "PASS" if not failures else "FAIL", "authorized": True,
            "access_policy": access_policy, "asset_count": len(self.manifest.entries),
            "verified_asset_count": asset_verified, "bundle_count": len(self.manifest.bundles),
            "verified_bundle_count": bundle_verified, "failures": failures,
            "assets": self.asset_states(), "bundles": self.bundle_states(),
        }

    def as_manifest(self):
        rel_root = self.context.asset_root.relative_to(self.context.project_root).as_posix() or "."
        return {
            "manifest_sha256": self.manifest.manifest_sha256,
            "manifest_variant": "project-registry",
            "manifest_id": self.manifest.registry_id,
            "manifest_version": self.manifest.registry_version,
            "entry_count": len(self.manifest.entries),
            "bundle_count": len(self.manifest.bundles),
            "asset_root_relative_to_project": rel_root,
            "assets": {
                (ref.logical_id if len(self.manifest.versions_by_id[ref.logical_id]) == 1
                 else f"{ref.logical_id}@{ref.version}"): {
                    "version": ref.version, "asset_kind": ref.asset_kind,
                    "relative_path": ref.relative_path, "sha256": ref.sha256, "bytes": ref.bytes,
                    "aliases": list(ref.aliases), "consumer_roles": list(ref.consumer_roles),
                }
                for ref in sorted(self.manifest.entries, key=lambda item: (item.logical_id, item.version))
            },
            "bundles": {
                (bundle.logical_id if len(self.manifest.bundle_versions_by_id[bundle.logical_id]) == 1
                 else f"{bundle.logical_id}@{bundle.version}"): {
                    "version": bundle.version, "bundle_kind": bundle.bundle_kind,
                    "member_count": len(bundle.members), "aliases": list(bundle.aliases),
                    "consumer_roles": list(bundle.consumer_roles),
                }
                for bundle in sorted(self.manifest.bundles, key=lambda item: (item.logical_id, item.version))
            },
        }
