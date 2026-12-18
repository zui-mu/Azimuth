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
from pathlib import Path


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

    def __init__(self, asset_root, manifest_path=None):
        root = Path(asset_root).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Asset root is not an existing directory: {root}")
        manifest_file = Path(manifest_path).expanduser().resolve() if manifest_path is not None else DEFAULT_MANIFEST_PATH
        parsed = parse_runtime_manifest(manifest_file)
        entries = parsed["entries"]
        paths, expected = {}, {}
        for entry in entries:
            logical_id, rel, expected_sha = entry["logical_id"], entry["path"], entry["expected_sha256"]
            path = (root / rel).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Runtime asset escapes asset root: {logical_id} -> {rel}")
            if not path.is_file():
                raise ValueError(f"Runtime asset missing: {logical_id} at {rel}")
            actual = _sha256(path)
            if actual != expected_sha:
                raise ValueError(f"Runtime asset identity mismatch: {logical_id} {actual} != {expected_sha}")
            paths[logical_id] = path
            expected[logical_id] = expected_sha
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
        self._roles = ROLE_MAP[self.variant]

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
            "assets": {k: {"path": str(v), "sha256": self._expected[k]} for k, v in sorted(self._paths.items())},
        }
