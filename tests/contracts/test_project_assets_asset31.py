import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent.parent if ROOT.parent.name == ".worktrees" else ROOT
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from azimuth.adapters.assets import (  # noqa: E402
    AssetResolver, RuntimeAssets, _validate_relative_path,
)
from azimuth.pipeline.expanded_inference import (  # noqa: E402
    _legacy_alias_root, _legacy_path_aliases,
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _load_guard():
    spec = importlib.util.spec_from_file_location("check_architecture_asset31", ROOT / "scripts/check_architecture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def _make_project():
    tmp = Path(tempfile.mkdtemp(prefix="az_asset31_"))
    project = tmp / "project"
    (project / ".git").mkdir(parents=True)
    for marker in ("AGENTS.md", "SPEC.md", "architecture.md"):
        (project / marker).write_text("marker\n", encoding="utf-8")
    return tmp, project


def _entry(lid, rel, data, *, kind="furniture_asset", role=None, legacy=None, alias=None):
    return {
        "logical_id": lid, "version": "v1", "asset_kind": kind, "relative_path": rel,
        "sha256": sha(data), "bytes": len(data), "source": "fixture",
        "license": "project_internal", "visibility": "local_project",
        "lifecycle_status": "active_project_working", "compatibility": [],
        "consumer_roles": [role] if role else [], "aliases": [alias] if alias else [],
        "legacy_relative_paths": list(legacy or []),
    }


def _write_registry(project, assets, bundles):
    doc = {"schema_version": 3, "registry_id": "azimuth.project_assets",
           "registry_version": "Asset-3-v1", "description": "fixture",
           "assets": assets, "bundles": bundles}
    p = project / "configs/assets/project_assets_v1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def _bundle(lid, members, *, kind="character_bundle", visibility="local_project",
            lifecycle="active_project_working", role=None, aliases=None):
    return {
        "logical_id": lid, "version": "v1", "bundle_kind": kind, "source": "fixture",
        "license": "project_internal", "visibility": visibility, "lifecycle_status": lifecycle,
        "compatibility": [], "consumer_roles": [role] if role else [], "aliases": list(aliases or []),
        "description": "fixture", "depends_on": [], "members": list(members),
    }


class Asset31DefaultLayoutAndManifestTests(unittest.TestCase):
    def setUp(self):
        self.registry = ROOT / "configs/assets/project_assets_v1.json"
        self.doc = json.loads(self.registry.read_text(encoding="utf-8"))
        self.by_id = {a["logical_id"]: a for a in self.doc["assets"]}
        self.legacy = json.loads((ROOT / "configs/architecture/expanded_runtime_assets.json").read_text(encoding="utf-8"))
        self.legacy_paths = {e["logical_id"]: e["path"] for e in self.legacy["assets"]}
        self.restored_ids = {
            "upper_encoder", "lower_encoder", "expanded_selection_outcome", "expanded_decision",
            "expanded_weights", "expanded_training_manifest", "geometry_decision",
            "geometry_training_manifest", "geometry_weights", "upper_landmark_weights",
            "pose_mesh_contact_stage4",
        }

    @unittest.skipUnless((PROJECT / "outputs/training/combined_motion_study/results/outcome.json").is_file(),
                         "project-root historical default-entry assets unavailable")
    def test_default_entry_historical_layout_restored_without_duplicate_copy_and_guard_passes(self):
        for lid in sorted(self.restored_ids):
            a = self.by_id[lid]
            self.assertEqual(a["relative_path"], self.legacy_paths[lid])
            self.assertIn("historical_default_entry_path_required", a["compatibility"])
            path = PROJECT / a["relative_path"]
            self.assertTrue(path.is_file(), path)
            self.assertFalse(Path(a["relative_path"]).is_absolute())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), a["sha256"])
            self.assertEqual(path.stat().st_size, a["bytes"])
            former = [p for p in a["legacy_relative_paths"] if p.startswith("assets/models/trained/")]
            self.assertEqual(len(former), 1)
            self.assertFalse((PROJECT / former[0]).exists())
        self.assertFalse((PROJECT / "assets/models/trained").exists())
        guard = _load_guard()
        failures, report = guard.check_asset_governance(ROOT)
        self.assertEqual(failures, [])
        self.assertEqual(len(report["historical_default_entry_layout_exceptions"]), 11)

    def test_default_manifest_without_explicit_path_and_same_root_alias_source(self):
        default_aliases = _legacy_path_aliases(None)
        explicit_aliases = _legacy_path_aliases(str(ROOT / "configs/architecture/expanded_runtime_assets.json"))
        self.assertEqual(default_aliases, explicit_aliases)
        self.assertEqual(len(default_aliases), 13)
        self.assertEqual(default_aliases["upper_encoder"], self.legacy_paths["upper_encoder"])
        if all((PROJECT / v).is_file() for v in default_aliases.values()):
            default_assets = RuntimeAssets(PROJECT, None, path_aliases=default_aliases, alias_root=PROJECT)
            self.assertEqual(default_assets.entry_count, 13)
            self.assertEqual(default_assets.variant, "legacy-13")
            self.assertTrue(all(default_assets.path_source(lid) == "legacy_manifest_path"
                                for lid in default_assets.paths()) if hasattr(default_assets, "paths")
                            else all(default_assets.path_source(e["logical_id"]) == "legacy_manifest_path"
                                     for e in self.legacy["assets"]))
            manifest = default_assets.as_manifest()
            self.assertEqual(manifest["assets"]["upper_encoder"]["source"], "legacy_manifest_path")
            self.assertEqual(manifest["assets"]["upper_encoder"]["relative_path"], self.legacy_paths["upper_encoder"])
        compact_manifest = ROOT / "configs/architecture/expanded_runtime_compact_v1.json"
        compact_aliases = _legacy_path_aliases(compact_manifest)
        compact = RuntimeAssets(PROJECT, compact_manifest,
                                path_aliases=compact_aliases,
                                alias_root=_legacy_alias_root())
        self.assertEqual(compact.variant, "compact-10")
        self.assertEqual(compact.entry_count, 10)
        # Same asset_root == alias_root; only the actually selected relative path determines source.
        self.assertEqual(compact.path_source("human.neutral_template"), "canonical_alias")
        self.assertEqual(compact.path_source("weights.expanded"), "canonical_alias")
        compact_doc = json.loads(compact_manifest.read_text(encoding="utf-8"))
        compact_summary = compact.as_manifest()
        for e in compact_doc["assets"]:
            lid = e["logical_id"]
            self.assertEqual(compact.path_source(lid), "canonical_alias")
            self.assertTrue(compact.path(lid).is_relative_to(PROJECT))
            self.assertEqual(compact_summary["assets"][lid]["relative_path"], compact_aliases[lid])
            self.assertEqual(compact_summary["assets"][lid]["source"], "canonical_alias")

    def test_resolution_sources_distinguish_registry_asset_and_bundle_member(self):
        tmp, project = _make_project()
        try:
            data = b"shared-asset"
            _write(project, "assets/a.bin", data)
            a = _entry("a", "assets/a.bin", data, kind="model_weights", role="main")
            b = _bundle("character.fixture", [{"role": "template", "asset_id": "a", "asset_version": "v1"}],
                        kind="character_bundle", role="fixture.role")
            reg = _write_registry(project, [a], [b])
            resolver = AssetResolver.from_registry_file(reg, project_root=project, source_root=project)
            resolved = resolver.resolve_role("main", verify_content=True)
            self.assertEqual(resolved.resolution_source, "registry_asset")
            bundle = resolver.resolve_bundle_role("fixture.role", verify_content=True)
            self.assertEqual(bundle.members[0].resolution_source, "bundle_member")
            records = resolver.access_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(set(records[0]["resolution_sources"]), {"registry_asset", "bundle_member"})
            self.assertEqual(resolver.bundle_access_records()[0]["members"][0]["resolution_source"], "bundle_member")
            self.assertEqual(resolver.verified_bundles()[0]["members"][0]["resolution_source"], "bundle_member")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Asset31MetadataCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp, self.project = _make_project()
        self.resolver_for_project = None

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_business_metadata_legacy_references_hash_binding_provenance_and_sealed_skip(self):
        mesh_data = b"mesh-fixture"
        _write(self.project, "assets/furniture/foo/v1/foo.obj", mesh_data)
        asset = _entry("furniture.foo.cad_mesh", "assets/furniture/foo/v1/foo.obj", mesh_data,
                       kind="furniture_asset", legacy=["model/furniture/foo/foo.obj"])
        sealed_bundle = _bundle("furniture.sealed_demo.sealed", [], kind="sealed_bundle",
                                visibility="sealed_audit", lifecycle="sealed_evidence", aliases=[])
        reg = _write_registry(self.project, [asset], [sealed_bundle])
        resolver = AssetResolver.from_registry_file(reg, project_root=self.project, source_root=self.project,
                                                    access_policy="asset_audit")
        asset_json = self.project / "assets/furniture/foo/v1/asset.json"
        asset_json.write_text(json.dumps({
            "id": "foo", "cad": "furniture/foo/foo.obj", "cad_sha256": sha(mesh_data),
            "source": "Z:/historical/private/source.blend", "use": "local_development",
        }), encoding="utf-8")
        result = resolver.resolve_asset_json_members(asset_json)
        self.assertEqual(result["status"], "resolved")
        self.assertEqual(result["reference_class"], "B_business_member_relations")
        cad = result["members"]["cad"]
        self.assertEqual(cad["logical_id"], "furniture.foo.cad_mesh")
        self.assertEqual(cad["resolution_source"], "registry_asset")
        self.assertEqual(cad["relative_path"], "assets/furniture/foo/v1/foo.obj")
        self.assertTrue(cad["path"].is_file())
        self.assertEqual(cad["sha256"], sha(mesh_data))
        self.assertFalse(cad["reference_path_exists_now"])
        self.assertEqual(result["historical_provenance"]["source"], "Z:/historical/private/source.blend")
        self.assertIn("source", result["historical_provenance_fields"])
        self.assertTrue(result["hash_bindings"]["cad_sha256"]["match"])
        # wrong declared hash fails before returning a resolved member
        asset_json.write_text(json.dumps({
            "id": "foo", "cad": "furniture/foo/foo.obj", "cad_sha256": "0" * 64,
        }), encoding="utf-8")
        with self.assertRaises(ValueError):
            resolver.resolve_asset_json_members(asset_json)
        # sealed asset.json is skipped before parsing/reading its private content
        sealed_json = self.project / "assets/sealed_demo/v1/asset.json"
        sealed_json.parent.mkdir(parents=True, exist_ok=True)
        sealed_json.write_text("NOT-JSON-PRIVATE-SENTINEL", encoding="utf-8")
        skipped = resolver.resolve_asset_json_members(sealed_json)
        self.assertEqual(skipped["status"], "skipped_no_private_read")
        self.assertEqual(skipped["reference_class"], "E_sealed_historical_evidence")
        self.assertEqual(skipped["file_reads"], 0)
        self.assertEqual(skipped["members"], {})

    def test_catalogue_resolves_registry_and_unmoved_paths_without_reading_sealed(self):
        unmigrated = b"unmigrated-mesh"
        _write(self.project, "model/furniture/unmigrated/chair.obj", unmigrated)
        sealed_path = "model/furniture/sealed_demo/private.obj"
        catalogue = self.project / "model/.catalogue/assets.json"
        catalogue.parent.mkdir(parents=True, exist_ok=True)
        catalogue.write_text(json.dumps({
            "schema": "fixture", "asset_root": "..",
            "character": None,
            "furniture": [
                {"id": "unmigrated", "cad": "furniture/unmigrated/chair.obj",
                 "cad_sha256": sha(unmigrated), "source": "Z:/historical/provenance.obj"},
                {"id": "sealed_demo", "cad": "furniture/sealed_demo/private.obj",
                 "cad_sha256": "f" * 64},
            ],
            "interaction_poses": [],
        }), encoding="utf-8")
        resolver = AssetResolver.from_registry_file(
            _write_registry(self.project, [], [_bundle("furniture.sealed_demo.sealed", [], kind="sealed_bundle",
                                                       visibility="sealed_audit", lifecycle="sealed_evidence")]),
            project_root=self.project, source_root=self.project, access_policy="asset_audit")
        result = resolver.resolve_catalogue(catalogue)
        self.assertEqual(result["counts"]["sealed_entries_skipped"], 1)
        self.assertEqual(result["counts"]["resolved_legacy_unchanged"], 1)
        self.assertEqual(result["counts"]["resolved_via_registry"], 0)
        unmoved = result["furniture"][0]
        self.assertEqual(unmoved["status"], "resolved")
        self.assertEqual(unmoved["members"]["cad"]["resolution_source"], "legacy_model_path_unchanged")
        self.assertEqual(unmoved["historical_provenance"]["source"], "Z:/historical/provenance.obj")
        sealed = result["furniture"][1]
        self.assertEqual(sealed["status"], "skipped_no_private_read")
        self.assertEqual(sealed["file_reads"], 0)
        self.assertEqual(sealed["members"], {})

    @unittest.skipUnless((PROJECT / "model/.catalogue/assets.json").is_file()
                         and (PROJECT / "assets/humans/smplx_neutral/v1/asset.json").is_file(),
                         "local licensed/migrated business metadata unavailable")
    def test_actual_representative_metadata_catalogue_reads_and_sealed_skip(self):
        resolver = AssetResolver.from_registry_file(
            "configs/assets/project_assets_v1.json", project_root=PROJECT, source_root=ROOT,
            asset_root=PROJECT, access_policy="asset_audit")
        human = resolver.resolve_asset_json_members(PROJECT / "assets/humans/smplx_neutral/v1/asset.json")
        self.assertEqual(human["status"], "resolved")
        self.assertEqual(human["members"]["template"]["logical_id"], "smplx_neutral_template")
        self.assertEqual(human["members"]["template"]["relative_path"],
                         "model/characters/smplx_neutral/SMPLX_NEUTRAL.npz")
        self.assertEqual(human["members"]["template"]["resolution_source"], "registry_asset")
        self.assertTrue(human["members"]["template"]["path"].is_file())
        self.assertIn("source_binding", human["historical_provenance_fields"])
        furniture = resolver.resolve_asset_json_members(PROJECT / "assets/furniture/legacy_hard_chair/v1/asset.json")
        self.assertEqual(furniture["members"]["cad"]["logical_id"], "chair_cad_mesh")
        self.assertEqual(furniture["members"]["cad"]["resolution_source"], "bundle_member")
        self.assertEqual(furniture["members"]["cad"]["relative_path"], "model/chair.obj")
        self.assertTrue(furniture["members"]["cad"]["path"].is_file())
        furniture2 = resolver.resolve_asset_json_members(
            PROJECT / "assets/furniture/chair_side_panel_arm_dev/v1/asset.json")
        self.assertEqual(furniture2["members"]["cad"]["logical_id"], "furniture.chair_side_panel_arm_dev.cad_mesh")
        self.assertTrue(furniture2["members"]["surfaces"]["path"].is_file())
        self.assertEqual(furniture2["members"]["surfaces"]["relative_path"],
                         "assets/furniture/chair_side_panel_arm_dev/v1/surfaces.json")
        pose = resolver.resolve_asset_json_members(
            PROJECT / "assets/poses/chair_side_panel_arm_dev/seated_wave/v1/asset.json")
        self.assertEqual(pose["members"]["blend"]["logical_id"], "interaction_pose.seated_wave.blend")
        self.assertTrue(pose["members"]["pose"]["path"].is_file())
        self.assertEqual(pose["members"]["source_certificate"]["relative_path"],
                         "assets/poses/chair_side_panel_arm_dev/seated_wave/v1/source_certificate.json")
        self.assertTrue(set(pose["historical_provenance_fields"]) >=
                        {"source_pose", "original_certificate", "compiled_case", "source_blend"})
        catalogue = resolver.resolve_catalogue(PROJECT / "model/.catalogue/assets.json")
        self.assertEqual(catalogue["counts"]["entries"], 41)
        self.assertEqual(catalogue["counts"]["legacy_missing_refs_resolved_via_registry"], 33)
        self.assertEqual(catalogue["counts"]["resolved_via_registry"], 34)
        self.assertEqual(catalogue["counts"]["sealed_entries_skipped"], 1)
        self.assertGreater(catalogue["counts"]["resolved_legacy_unchanged"], 0)
        sealed = next(e for e in catalogue["furniture"] if e["id"] == "l5_sofa_holdout")
        self.assertEqual(sealed["status"], "skipped_no_private_read")
        self.assertEqual(sealed["file_reads"], 0)
        self.assertEqual(sealed["members"], {})
        unmoved = next(e for e in catalogue["furniture"]
                       if any(m["resolution_source"] == "legacy_model_path_unchanged" for m in e["members"].values()))
        self.assertEqual(unmoved["status"], "resolved")
        self.assertTrue(any(m["path"].is_file() for m in unmoved["members"].values()))


class AccessParityTests(unittest.TestCase):
    def setUp(self):
        tmp, self.project = _make_project()
        self.addCleanup(shutil.rmtree, tmp)
        data = b"fixture"
        protected = _entry("target", "assets/private.bin", data, role="target_role",
                           alias="alternate", legacy=["model/old.bin", "model/older.bin"])
        protected["visibility"] = "training_supervision"
        child = _entry("child", "assets/member.bin", data)
        bundle = _bundle("restricted", [{"role": "sample", "asset_id": "child",
                                         "asset_version": "v1", "relative_path": "model/member.bin", "sha256": sha(data)}],
                         visibility="training_supervision")
        for item in (protected, child):
            _write(self.project, item["relative_path"], data)
        self.reg = _write_registry(self.project, [protected, child], [bundle])
        self.meta = _write(self.project, "model/asset.json", b'{"pose":"old.bin"}')
        self.catalogue = _write(self.project, "model/assets.json", b'{"interaction_poses":[{"pose":"old.bin"}]}')
        _write(self.project, "model/unknown.bin", data)

    def resolver(self, policy):
        return AssetResolver.from_registry_file(self.reg, project_root=self.project,
                                                source_root=self.project, access_policy=policy)

    def test_denial_before_io_even_after_audit(self):
        from unittest.mock import patch
        resolver = self.resolver("runtime_inference")
        resolver.audit_integrity(authorized=True)
        requests = [
            (resolver.resolve, "target"), (resolver.resolve, "alternate"),
            (resolver.resolve_role, "target_role"), (resolver.resolve, "child"),
            (resolver.resolve_bundle, "restricted"),
            (resolver.resolve_asset_json_members, self.meta),
            (resolver.resolve_catalogue, self.catalogue),
            *((resolver.resolve_legacy_reference, path) for path in
              ("old.bin", "older.bin", "assets/private.bin", "member.bin",
               "assets/member.bin", "unknown.bin", "model/UNKNOWN.bin")),
        ]
        with patch.object(resolver, "_verify_asset_content") as verify, \
                patch.object(resolver, "_ensure_asset_path") as ensure, \
                patch.object(resolver, "_resolve_metadata_file") as metadata, \
                patch("azimuth.adapters.assets._sha256") as digest:
            for func, key in requests:
                for flag in (False, True):
                    with self.subTest(func=func.__name__, key=key, verify=flag):
                        with self.assertRaisesRegex(ValueError, "Access denied"):
                            func(key, verify_content=flag)
            for consumer in (verify, ensure, metadata, digest):
                consumer.assert_not_called()

    def test_registered_public_inputs_and_protected_path(self):
        data = b"public"
        entries = []
        for kind in ("human_template", "furniture_asset"):
            path = f"model/{kind}.bin"
            _write(self.project, path, data)
            entries.append(_entry(kind, path, data, kind=kind))
        self.reg = _write_registry(self.project, entries, [])
        runtime = self.resolver("runtime_inference")
        for item in entries:
            self.assertEqual(runtime.resolve(item["logical_id"]).path,
                             runtime.resolve_legacy_reference(item["relative_path"])["path"])

    def test_permissions_follow_task(self):
        runtime = self.resolver("runtime_inference")
        with self.assertRaisesRegex(ValueError, "Access denied"):
            runtime.manifest_version_path(runtime.manifest.entries[0])
        for policy in ("asset_audit", "training"):
            resolver = self.resolver(policy)
            self.assertEqual(resolver.resolve_legacy_reference("old.bin")["logical_id"], "target")
        with self.assertRaisesRegex(ValueError, "Access denied"):
            self.resolver("scoring").resolve_legacy_reference("old.bin")
        audit = self.resolver("asset_audit")
        self.assertEqual(audit.resolve_legacy_reference("unknown.bin")["path"].read_bytes(), b"fixture")
        self.assertEqual(audit.resolve_asset_json_members(self.meta)["members"]["pose"]["logical_id"], "target")


if __name__ == "__main__":
    unittest.main()
