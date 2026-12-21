import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from azimuth.adapters.assets import (  # noqa: E402
    PROJECT_ASSET_REGISTRY_ID, PROJECT_ASSET_REGISTRY_SCHEMA_VERSION,
    PROJECT_ASSET_REGISTRY_VERSION, AssetResolver, resolve_project_context,
    resolve_project_target, verify_loaded_source_root,
)
from azimuth.pipeline.expanded_inference import run_expanded  # noqa: E402

PY = sys.executable


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_project():
    tmp = Path(tempfile.mkdtemp(prefix="az_asset2b_"))
    project = tmp / "project"
    (project / ".git").mkdir(parents=True)
    for marker in ("AGENTS.md", "SPEC.md", "architecture.md"):
        (project / marker).write_text("marker\n", encoding="utf-8")
    return tmp, project


def entry(lid, rel, data, *, role=None, aliases=None, kind="model_weights", version="v1", **overrides):
    item = {
        "logical_id": lid, "version": version, "asset_kind": kind, "relative_path": rel,
        "sha256": sha(data), "bytes": len(data), "source": "fixture",
        "license": "project_internal", "visibility": "local_project",
        "lifecycle_status": "frozen_required", "compatibility": ["fixture"],
        "consumer_roles": [role] if role else [], "aliases": list(aliases or []),
    }
    item.update(overrides)
    return item


def bundle(lid, members, *, role=None, kind="model_bundle", aliases=None, depends_on=None, **overrides):
    item = {
        "logical_id": lid, "version": "v1", "bundle_kind": kind, "source": "fixture",
        "license": "project_internal", "visibility": "local_project",
        "lifecycle_status": "active_project_working", "compatibility": ["fixture"],
        "consumer_roles": [role] if role else [], "aliases": list(aliases or []),
        "description": "fixture bundle", "depends_on": list(depends_on or []),
        "members": list(members),
    }
    item.update(overrides)
    return item


def registry_doc(entries, bundles=None):
    return {
        "schema_version": PROJECT_ASSET_REGISTRY_SCHEMA_VERSION,
        "registry_id": PROJECT_ASSET_REGISTRY_ID, "registry_version": PROJECT_ASSET_REGISTRY_VERSION,
        "description": "fixture", "assets": list(entries), "bundles": list(bundles or []),
    }


def write_asset(project, rel, data):
    path = project / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class Asset2BResolverBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp, self.project = make_project()
        self.extra = []

    def tearDown(self):
        for p in self.extra:
            try:
                if os.path.islink(p) or getattr(os.path, "isjunction", lambda x: False)(p):
                    os.rmdir(p)
            except OSError:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_resolver(self, entries, bundles=None, **kwargs):
        path = self.project / "configs/assets/registry.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(registry_doc(entries, bundles), ensure_ascii=False, indent=2), encoding="utf-8")
        return AssetResolver.from_registry_file(
            "configs/assets/registry.json", project_root=self.project, source_root=self.project, **kwargs)

    def test_lazy_validation_only_reads_required_dependencies_and_audits_separately(self):
        needed = b"needed"
        write_asset(self.project, "assets/needed.bin", needed)
        resolver = self.make_resolver([
            entry("needed", "assets/needed.bin", needed, role="main"),
            entry("unrelated", "assets/missing.bin", b"missing"),
        ])
        self.assertEqual(len(resolver.verified_assets()), 0)
        resolved = resolver.validate_roles(["main"])
        self.assertEqual([item.ref.logical_id for item in resolved], ["needed"])
        self.assertEqual(len(resolver.verified_assets()), 1)
        states = {row["logical_id"]: row["verification_state"] for row in resolver.asset_states()}
        self.assertEqual(states, {"needed": "content_verified", "unrelated": "declared"})
        with self.assertRaises(ValueError) as cm:
            resolver.audit_integrity()
        self.assertIn("authorization", str(cm.exception))
        audit = resolver.audit_integrity(authorized=True)
        self.assertEqual(audit["status"], "FAIL")
        self.assertEqual(audit["verified_asset_count"], 1)
        self.assertTrue(any(f["logical_id"] == "unrelated" for f in audit["failures"]))

    def test_required_asset_missing_wrong_hash_and_wrong_size_fail_before_use(self):
        data = b"required-asset"
        rel = "assets/a.bin"
        resolver = self.make_resolver([entry("a", rel, data, role="main")])
        with self.assertRaises(ValueError) as cm:
            resolver.validate_roles(["main"])
        self.assertIn("unavailable", str(cm.exception))
        write_asset(self.project, rel, data)
        resolver = self.make_resolver([entry("a", rel, data, role="main", sha256="0" * 64)])
        with self.assertRaises(ValueError) as cm:
            resolver.path_role("main")
        self.assertIn("identity mismatch", str(cm.exception))
        resolver = self.make_resolver([entry("a", rel, data, role="main", bytes=len(data) + 1)])
        with self.assertRaises(ValueError) as cm:
            resolver.validate_roles(["main"])
        self.assertIn("byte size mismatch", str(cm.exception))

    def test_unverified_content_is_never_reported_as_verified(self):
        data = b"asset-content"
        write_asset(self.project, "assets/a.bin", data)
        resolver = self.make_resolver([entry("a", "assets/a.bin", data)], verify_content=False)
        resolved = resolver.resolve("a")
        self.assertFalse(resolved.content_verified)
        self.assertEqual(resolved.verification_state, "path_checked")
        self.assertEqual(resolver.verified_assets(), [])
        self.assertEqual(resolver.asset_states()[0]["verification_state"], "path_checked")
        # Explicit formal path consumption forces content verification and succeeds.
        self.assertEqual(resolver.path("a").read_bytes(), data)
        self.assertEqual(len(resolver.verified_assets()), 1)
        # A different resolver that skips content verification must still reject on formal path.
        resolver_bad = self.make_resolver([entry("a", "assets/a.bin", data, sha256="f" * 64)], verify_content=False)
        skipped = resolver_bad.resolve("a")
        self.assertFalse(skipped.content_verified)
        with self.assertRaises(ValueError):
            resolver_bad.path("a")
        self.assertEqual(resolver_bad.verified_assets(), [])

    def test_access_policy_blocks_restricted_visibility_lifecycle_kind_and_license_before_read(self):
        restricted = [
            entry("sealed", "assets/missing-sealed.bin", b"x", visibility="sealed_audit"),
            entry("history", "assets/history.bin", b"x", lifecycle_status="historical_training_output"),
            entry("scoring", "assets/scoring.bin", b"x", kind="scoring_asset"),
            entry("restricted", "assets/restricted.bin", b"x", license="restricted_license"),
            entry("supervision", "assets/supervision.bin", b"x", visibility="training_supervision", kind="human_asset"),
        ]
        for item in restricted[1:-1]:
            write_asset(self.project, item["relative_path"], b"x")
        write_asset(self.project, "assets/supervision.bin", b"x")
        resolver = self.make_resolver(restricted)
        for item in restricted:
            with self.subTest(logical_id=item["logical_id"]):
                with self.assertRaises(ValueError) as cm:
                    resolver.resolve(item["logical_id"])
                self.assertIn("access denied", str(cm.exception).lower())
        self.assertEqual(resolver.verified_assets(), [])
        training = self.make_resolver(restricted, access_policy="training")
        self.assertEqual(training.resolve("supervision").path.name, "supervision.bin")
        self.assertEqual(training.path("supervision").name, "supervision.bin")

    def test_role_resolution_preserves_version_and_digest_for_multi_version_assets(self):
        v1, v2 = b"alpha-v1", b"alpha-v2"
        write_asset(self.project, "assets/a_v1.bin", v1)
        write_asset(self.project, "assets/a_v2.bin", v2)
        resolver = self.make_resolver([
            entry("alpha", "assets/a_v1.bin", v1, version="v1"),
            entry("alpha", "assets/a_v2.bin", v2, version="v2", role="main"),
        ])
        resolved = resolver.resolve_role("main", verify_content=True)
        self.assertEqual(resolved.ref.logical_id, "alpha")
        self.assertEqual(resolved.ref.version, "v2")
        self.assertEqual(resolved.path.read_bytes(), v2)
        self.assertEqual(resolver.role_id("main"), "alpha")
        self.assertEqual(resolver.role_version("main"), "v2")
        self.assertEqual(resolver.role_digest("main"), sha(v2))
        self.assertEqual(resolver.path_role("main").read_bytes(), v2)
        with self.assertRaises(ValueError):
            resolver.path("alpha")
        self.assertEqual(resolver.path("alpha", version="v1").read_bytes(), v1)

    def test_bundle_members_required_presence_and_hash_changes_detected(self):
        d1, d2 = b"primary", b"secondary"
        write_asset(self.project, "assets/primary.bin", d1)
        write_asset(self.project, "assets/secondary.bin", d2)
        entries = [entry("primary", "assets/primary.bin", d1, role="main")]
        members = [
            {"role": "primary", "required": True, "asset_id": "primary", "asset_version": "v1"},
            {"role": "secondary", "required": True, "relative_path": "assets/secondary.bin",
             "sha256": sha(d2), "bytes": len(d2)},
        ]
        resolver = self.make_resolver(entries, [bundle("bundle.sample", members, role="sample.bundle")])
        resolved = resolver.resolve_bundle_role("sample.bundle", verify_content=True)
        self.assertTrue(resolved.content_verified)
        self.assertEqual(len(resolved.members), 2)
        self.assertRegex(resolved.digest, r"^[0-9a-f]{64}$")
        self.assertEqual(resolved.members[1].path.read_bytes(), d2)
        write_asset(self.project, "assets/secondary.bin", b"secondari")
        with self.assertRaises(ValueError) as cm:
            resolver.resolve_bundle_role("sample.bundle", verify_content=True)
        self.assertIn("identity mismatch", str(cm.exception))
        (self.project / "assets/secondary.bin").unlink()
        with self.assertRaises(ValueError) as cm:
            self.make_resolver(entries, [bundle("bundle.sample", members, role="sample.bundle")]).resolve_bundle("bundle.sample")
        self.assertIn("unavailable", str(cm.exception))
        bad_members = [{"role": "x", "asset_id": "does-not-exist"}]
        with self.assertRaises(ValueError):
            self.make_resolver(entries, [bundle("bundle.bad", bad_members)])

    def test_bundle_reuses_existing_same_hash_entity_without_duplicate_copy(self):
        data = b"shared-content"
        write_asset(self.project, "assets/a.bin", data)
        entries = [entry("a", "assets/a.bin", data, role="main")]
        members = [
            {"role": "primary", "asset_id": "a", "asset_version": "v1"},
            {"role": "alias", "asset_id": "a", "asset_version": "v1",
             "relative_path": "assets/alias/a.bin", "sha256": sha(data), "bytes": len(data)},
        ]
        # Asset-alias paths are provenance only: no second physical file is required.
        self.assertFalse((self.project / "assets/alias/a.bin").exists())
        resolver = self.make_resolver(entries, [bundle("bundle.alias", members, role="alias.bundle")])
        resolved = resolver.resolve_bundle_role("alias.bundle", verify_content=True)
        alias_member = next(m for m in resolved.members if m.role == "alias")
        self.assertEqual(alias_member.asset_ref.logical_id, "a")
        self.assertEqual(alias_member.path.relative_to(self.project).as_posix(), "assets/a.bin")
        self.assertEqual(alias_member.member.relative_path, "assets/alias/a.bin")
        self.assertEqual(len(resolver.manifest.entries), 1)
        self.assertEqual(len([e for e in resolver.manifest.entries if e.sha256 == sha(data)]), 1)

    def test_sealed_bundle_is_identity_only_and_runtime_denied(self):
        resolver = self.make_resolver([], [bundle(
            "sealed.item", [], role="sealed.item", kind="sealed_bundle", visibility="sealed_audit",
            license="restricted_license", lifecycle_status="sealed_evidence")])
        with self.assertRaises(ValueError) as cm:
            resolver.resolve_bundle_role("sealed.item", verify_content=True)
        self.assertIn("access denied", str(cm.exception).lower())
        audit = self.make_resolver([], [bundle(
            "sealed.item", [], role="sealed.item", kind="sealed_bundle", visibility="sealed_audit",
            license="restricted_license", lifecycle_status="sealed_evidence")], access_policy="asset_audit")
        resolved = audit.resolve_bundle_role("sealed.item", verify_content=True)
        self.assertFalse(resolved.content_verified)
        self.assertEqual(resolved.verification_state if hasattr(resolved, "verification_state") else audit.bundle_states()[0]["verification_state"], "restricted_identity_only")
        self.assertEqual(audit.verified_bundles(), [])
        self.assertEqual(audit.bundle_states()[0]["verification_state"], "restricted_identity_only")

    def test_project_target_paths_independent_of_cwd_and_source_root_mismatch_rejected(self):
        context = resolve_project_context(self.project, source_root=self.project)
        saved = os.getcwd()
        other = self.tmp / "other_cwd"; other.mkdir()
        try:
            os.chdir(other)
            target_a = resolve_project_target(context, "runs/new/out", label="RunRoot",
                                               must_not_exist=True, allow_missing_parent=True)
            os.chdir(self.project)
            target_b = resolve_project_target(context, "runs/new/out", label="RunRoot",
                                               must_not_exist=True, allow_missing_parent=True)
        finally:
            os.chdir(saved)
        self.assertEqual(target_a, target_b)
        self.assertTrue(target_a.is_relative_to(self.project.resolve()))
        existing = self.project / "existing"; existing.mkdir()
        with self.assertRaises(ValueError):
            resolve_project_target(context, existing, label="RunRoot", must_not_exist=True, allow_missing_parent=True)
        with self.assertRaises(ValueError):
            resolve_project_target(context, self.tmp / "outside", label="RunRoot", must_not_exist=True, allow_missing_parent=True)
        with self.assertRaises(ValueError):
            resolve_project_target(context, "missing-parent/file", label="Lock", must_not_exist=True, allow_missing_parent=False)
        with self.assertRaises(ValueError) as cm:
            verify_loaded_source_root(context)
        self.assertIn("SourceRoot does not match", str(cm.exception))

    def test_pipeline_rejects_wrong_source_root_before_inference(self):
        shutil.copytree(SRC, self.project / "src")
        other_source = self.project / "other_source"
        other_source.mkdir()
        case = self.project / "case"
        (case / "images").mkdir(parents=True)
        records = []
        for index, cid in enumerate(("cam_a", "cam_b", "cam_c")):
            Image.new("RGB", (64, 48), (index * 30, 10, 20)).save(case / "images" / f"{cid}.png")
            records.append({
                "id": cid, "image": f"images/{cid}.png", "width": 64, "height": 48,
                "K": [[50.0, 0.0, 32.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]],
                "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t": [0.0, 0.0, 2.0], "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            })
        (case / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
        out = self.project / "out_wrong_source"
        with self.assertRaises(ValueError) as cm:
            run_expanded(case, out, asset_registry="configs/assets/registry.json",
                         project_root=self.project, source_root=other_source)
        self.assertIn("SourceRoot does not match", str(cm.exception))
        self.assertFalse(out.exists())

    def test_actual_registry_policies_and_bundle_counts(self):
        registry = ROOT / "configs/assets/project_assets_v1.json"
        doc = json.loads(registry.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 3)
        self.assertEqual(len(doc["assets"]), 74)
        self.assertEqual(len(doc["bundles"]), 13)
        self.assertEqual(len({a["sha256"] for a in doc["assets"]}), len(doc["assets"]))
        sealed = next(b for b in doc["bundles"] if b["logical_id"] == "furniture.l5_sofa_holdout.sealed")
        self.assertEqual(sealed["visibility"], "sealed_audit")
        self.assertEqual(sealed["members"], [])
        mh = next(b for b in doc["bundles"] if b["logical_id"] == "model.multi_hmr")
        self.assertEqual(len(mh["members"]), 245)
        self.assertEqual(sum(1 for b in doc["bundles"] if b["bundle_kind"] == "interaction_pose_bundle"), 5)
        self.assertEqual(sum(1 for b in doc["bundles"] if b["bundle_kind"] == "furniture_bundle"), 4)


if __name__ == "__main__":
    unittest.main()
