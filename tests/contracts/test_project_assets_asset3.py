import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from azimuth.adapters.assets import AssetManifest, AssetResolver  # noqa: E402
from azimuth.pipeline.expanded_inference import _legacy_path_aliases  # noqa: E402


def _load_guard():
    spec = importlib.util.spec_from_file_location("check_architecture_asset3", ROOT / "scripts/check_architecture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write_asset(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _minimal_registry(root):
    runtime_roles = [
        "neutral_template", "chair", "upper_encoder", "lower_encoder", "expanded_weights",
        "expanded_outcome", "expanded_decision", "expanded_training", "geometry_decision", "geometry_training",
    ]
    assets = []
    for role in runtime_roles:
        lid = "asset_" + role
        rel = f"assets/runtime/{role}.bin"
        data = ("content-" + role).encode()
        _write_asset(root, rel, data)
        assets.append({
            "logical_id": lid, "version": "v1", "asset_kind": "model_weights", "relative_path": rel,
            "sha256": _sha(data), "bytes": len(data), "source": "fixture", "license": "project_internal",
            "visibility": "local_project", "lifecycle_status": "active_project_working",
            "compatibility": [], "consumer_roles": [role], "aliases": ["alias_" + role],
            "legacy_relative_paths": [f"outputs/training/{role}.bin"],
        })
    def bundle(lid, asset_id, member_role):
        return {
            "logical_id": lid, "version": "v1", "bundle_kind": "character_bundle" if lid.startswith("character") else "furniture_bundle",
            "source": "fixture", "license": "project_internal", "visibility": "local_project",
            "lifecycle_status": "active_project_working", "compatibility": [],
            "consumer_roles": [lid], "aliases": [], "description": "",
            "depends_on": [], "members": [{"role": member_role, "asset_id": asset_id, "asset_version": "v1"}],
        }
    bundles = [
        bundle("character.smplx_neutral", "asset_neutral_template", "template"),
        bundle("furniture.legacy_hard_chair", "asset_chair", "collision_contract"),
    ]
    doc = {"schema_version": 3, "registry_id": "azimuth.project_assets", "registry_version": "Asset-3-v1",
           "description": "fixture", "assets": assets, "bundles": bundles}
    p = root / "configs/assets/project_assets_v1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc, p


class Asset3UnifiedStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_asset3_"))
        self.project = self.tmp / "project"
        self.project.mkdir()
        (self.project / ".git").mkdir()
        for marker in ("AGENTS.md", "SPEC.md", "architecture.md"):
            (self.project / marker).write_text("marker\n", encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_actual_registry_schema3_canonical_paths_and_guard_pass(self):
        doc = json.loads((ROOT / "configs/assets/project_assets_v1.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 3)
        self.assertEqual(doc["registry_version"], "Asset-3-v1")
        self.assertEqual(len(doc["assets"]), 72)
        self.assertEqual(len(doc["bundles"]), 13)
        legacy = json.loads((ROOT / "configs/architecture/expanded_runtime_assets.json").read_text(encoding="utf-8"))
        legacy_paths = {e["logical_id"]: e["path"] for e in legacy["assets"]}
        restored_ids = {
            "upper_encoder", "lower_encoder", "expanded_selection_outcome", "expanded_decision",
            "expanded_weights", "expanded_training_manifest", "geometry_decision",
            "geometry_training_manifest", "geometry_weights", "upper_landmark_weights",
            "pose_mesh_contact_stage4",
        }
        by_id = {a["logical_id"]: a for a in doc["assets"]}
        for lid in restored_ids:
            a = by_id[lid]
            self.assertEqual(a["relative_path"], legacy_paths[lid], lid)
            self.assertIn("historical_default_entry_path_required", a["compatibility"], lid)
            self.assertTrue(any(p.startswith("assets/models/trained/") for p in a["legacy_relative_paths"]), lid)
        self.assertEqual(by_id["smplx_neutral_template"]["relative_path"],
                         "model/characters/smplx_neutral/SMPLX_NEUTRAL.npz")
        self.assertEqual(by_id["chair_cad"]["relative_path"], "model/chair.json")
        self.assertTrue(by_id["multi_hmr.checkpoint"]["relative_path"].startswith(
            "assets/models/pretrained/multi_hmr/v1/"))
        # legacy chair alias is provenance only; no physical legacy alias file is required or present.
        self.assertFalse((ROOT.parent / "model/furniture/legacy_hard_chair/chair.json").exists()
                         if ROOT.name == "asset-2" else False)
        guard = _load_guard()
        failures, report = guard.check_asset_governance(ROOT)
        self.assertEqual(failures, [])
        self.assertEqual(report["asset_count"], 72)
        self.assertEqual(report["bundle_count"], 13)
        self.assertEqual(len(report["historical_default_entry_layout_exceptions"]), 11)
        self.assertTrue(report["incremental_only"])

    def test_legacy_manifest_alias_map_points_to_canonical_protected_default_paths(self):
        aliases = _legacy_path_aliases(str(ROOT / "configs/architecture/expanded_runtime_assets.json"))
        self.assertEqual(aliases["upper_encoder"],
                         "outputs/training/arm_observation_refinement_study/upper/weights.pt")
        self.assertEqual(aliases["expanded_weights"],
                         "outputs/training/combined_motion_study/results/expanded/weights.pt")
        self.assertEqual(len(aliases), 13)

    def test_guard_detects_unregistered_duplicate_conflict_outputs_and_missing_bundle_ref(self):
        guard = _load_guard()
        doc, reg_path = _minimal_registry(self.project)
        failures, report = guard.check_asset_governance(self.project)
        self.assertEqual(failures, [], report)
        self.assertEqual(report["asset_count"], 10)
        # unregistered physical file under assets/
        extra = _write_asset(self.project, "assets/unregistered_copy.bin", b"copy")
        failures, _ = guard.check_asset_governance(self.project)
        self.assertTrue(any("unregistered file under unified assets root" in f for f in failures))
        extra.unlink()
        # duplicate logical_id/version and duplicate alias/role
        dup = dict(doc["assets"][0])
        doc2 = json.loads(reg_path.read_text(encoding="utf-8"))
        doc2["assets"].append(dup)
        doc2["assets"][1] = dict(doc2["assets"][1], aliases=[doc2["assets"][0]["aliases"][0]])
        reg_path.write_text(json.dumps(doc2), encoding="utf-8")
        failures, _ = guard.check_asset_governance(self.project)
        self.assertTrue(any("duplicate asset logical_id/version" in f for f in failures))
        self.assertTrue(any("duplicate/conflicting asset alias" in f for f in failures))
        # missing bundle member asset reference
        doc3 = json.loads(json.dumps(doc))
        doc3["bundles"][0]["members"][0]["asset_id"] = "missing-asset"
        reg_path.write_text(json.dumps(doc3), encoding="utf-8")
        failures, _ = guard.check_asset_governance(self.project)
        self.assertTrue(any("references missing asset_id" in f for f in failures))
        # runtime role canonical path under outputs/ is rejected
        doc4 = json.loads(json.dumps(doc))
        doc4["assets"][0]["relative_path"] = "outputs/training/neutral_template.bin"
        _write_asset(self.project, "outputs/training/neutral_template.bin", b"outputs")
        reg_path.write_text(json.dumps(doc4), encoding="utf-8")
        failures, _ = guard.check_asset_governance(self.project)
        self.assertTrue(any("runtime role" in f and "outputs" in f for f in failures))
        # restore valid, then formal source hardcoded outputs path detected
        reg_path.write_text(json.dumps(doc), encoding="utf-8")
        (self.project / "src/azimuth").mkdir(parents=True)
        (self.project / "src/azimuth/bad_paths.py").write_text('MODEL = "outputs/training/x.pt"\n', encoding="utf-8")
        failures, _ = guard.check_asset_governance(self.project)
        self.assertTrue(any("formal source directly references historical outputs/training" in f for f in failures))

    def test_alias_member_resolves_canonical_when_alias_path_missing(self):
        data = b"canonical"
        _write_asset(self.project, "assets/a.bin", data)
        entries = [{
            "logical_id": "a", "version": "v1", "asset_kind": "furniture_asset", "relative_path": "assets/a.bin",
            "sha256": _sha(data), "bytes": len(data), "source": "fixture", "license": "project_internal",
            "visibility": "local_project", "lifecycle_status": "active_project_working", "compatibility": [],
            "consumer_roles": [], "aliases": [],
        }]
        bundles = [{
            "logical_id": "bundle.a", "version": "v1", "bundle_kind": "furniture_bundle", "source": "fixture",
            "license": "project_internal", "visibility": "local_project", "lifecycle_status": "active_project_working",
            "compatibility": [], "consumer_roles": [], "aliases": [], "members": [
                {"role": "alias", "asset_id": "a", "asset_version": "v1",
                 "relative_path": "assets/legacy_alias_missing/a.bin", "sha256": _sha(data), "bytes": len(data)}],
        }]
        registry = self.project / "configs/assets/registry.json"
        registry.parent.mkdir(parents=True)
        registry.write_text(json.dumps({"schema_version": 3, "registry_id": "azimuth.project_assets",
                                        "registry_version": "Asset-3-v1", "assets": entries, "bundles": bundles}), encoding="utf-8")
        resolver = AssetResolver.from_registry_file(
            "configs/assets/registry.json", project_root=self.project, source_root=self.project)
        resolved = resolver.resolve_bundle("bundle.a", verify_content=True)
        self.assertTrue(resolved.content_verified)
        self.assertEqual(resolved.members[0].path, (self.project / "assets/a.bin").resolve())
        self.assertEqual(resolved.members[0].member.relative_path, "assets/legacy_alias_missing/a.bin")


if __name__ == "__main__":
    unittest.main()
