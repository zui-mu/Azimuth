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
    ASSET_KINDS, PROJECT_ASSET_REGISTRY_ID, PROJECT_ASSET_REGISTRY_SCHEMA_VERSION,
    PROJECT_ASSET_REGISTRY_VERSION, AssetManifest, AssetResolver, RuntimeAssets, resolve_project_context,
)
from azimuth.pipeline.run_lock import collect_input_identity  # noqa: E402

PY = sys.executable


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_project(name="project"):
    tmp = Path(tempfile.mkdtemp(prefix="az_asset2a_"))
    project = tmp / name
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


def registry_doc(entries, **overrides):
    doc = {
        "schema_version": PROJECT_ASSET_REGISTRY_SCHEMA_VERSION, "registry_id": PROJECT_ASSET_REGISTRY_ID,
        "registry_version": PROJECT_ASSET_REGISTRY_VERSION, "description": "fixture",
        "assets": list(entries),
    }
    doc.update(overrides)
    return doc


def write_asset(project, rel, data):
    path = project / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_registry(project, doc, rel="configs/assets/project_registry.json"):
    path = project / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def make_dir_link(link, target):
    link, target = Path(link), Path(target)
    try:
        link.symlink_to(target, target_is_directory=True)
        return
    except OSError:
        if os.name == "nt":
            proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                  capture_output=True, text=True)
            if proc.returncode == 0:
                return
        raise


class ProjectAssetRegistryTests(unittest.TestCase):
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

    def make_resolver(self, entries, **kwargs):
        doc = registry_doc(entries)
        write_registry(self.project, doc)
        return AssetResolver.from_registry_file(
            "configs/assets/project_registry.json", project_root=self.project,
            source_root=self.project, **kwargs)

    def test_legal_resolution_alias_mtime_and_no_fallback(self):
        data = b"asset-content"
        write_asset(self.project, "assets/a.bin", data)
        write_asset(self.project, "assets/other-newer.bin", b"other")
        resolver = self.make_resolver([entry("alpha", "assets/a.bin", data, role="main", aliases=["legacy.alpha"])])
        ref = resolver.resolve("legacy.alpha")
        self.assertEqual(ref.ref.logical_id, "alpha")
        self.assertEqual(ref.matched_by, "alias")
        self.assertEqual(ref.path.read_bytes(), data)
        self.assertEqual(resolver.role_id("main"), "alpha")
        self.assertEqual(resolver.path_role("main").read_bytes(), data)
        self.assertEqual(resolver.digest("alpha"), sha(data))
        resolver.path("alpha").touch()
        self.assertEqual(resolver.resolve("alpha").path.read_bytes(), data)
        with self.assertRaises(ValueError):
            resolver.resolve("unknown-id")
        self.assertEqual(len(resolver.access_records()), 1)
        self.assertEqual(resolver.access_records()[0]["roles"], ["main"])
        self.assertEqual(len(resolver.verified_assets()), 1)

    def test_missing_file_wrong_hash_and_wrong_size_rejected_before_use(self):
        data = b"asset-content"
        rel = "assets/a.bin"
        resolver = self.make_resolver([entry("alpha", rel, data)])
        self.assertEqual(resolver.asset_states()[0]["verification_state"], "declared")
        with self.assertRaises(ValueError) as cm:
            resolver.validate_assets(["alpha"])
        self.assertIn("unavailable", str(cm.exception))
        write_asset(self.project, rel, data)
        resolver = self.make_resolver([entry("alpha", rel, data, sha256="0" * 64)])
        with self.assertRaises(ValueError) as cm:
            resolver.validate_assets(["alpha"])
        self.assertIn("identity mismatch", str(cm.exception))
        resolver = self.make_resolver([entry("alpha", rel, data, bytes=len(data) + 1)])
        with self.assertRaises(ValueError) as cm:
            resolver.validate_assets(["alpha"])
        self.assertIn("byte size mismatch", str(cm.exception))

    def test_path_escape_absolute_backslash_and_cross_project_rejected(self):
        data = b"x"
        write_asset(self.project, "assets/a.bin", data)
        for rel in ("../outside.bin", "/absolute.bin", "assets\\a.bin", "C:/external.bin"):
            with self.subTest(rel=rel):
                with self.assertRaises(ValueError):
                    self.make_resolver([entry("alpha", rel, data)])
        other = self.project.parent / "other_project"
        other.mkdir(parents=True)
        other_registry = other / "registry.json"
        other_registry.write_text(json.dumps(registry_doc([entry("alpha", "assets/a.bin", data)])), encoding="utf-8")
        with self.assertRaises(ValueError):
            AssetResolver.from_registry_file(other_registry, project_root=self.project, source_root=self.project)
        with self.assertRaises(ValueError):
            resolve_project_context(self.project, source_root=self.project, asset_root=other)

    def test_symlink_or_junction_redirect_rejected(self):
        data = b"linked-asset"
        real = self.project / "real_assets"
        write_asset(self.project, "real_assets/a.bin", data)
        link = self.project / "assets" / "linked"
        link.parent.mkdir(parents=True, exist_ok=True)
        make_dir_link(link, real)
        self.extra.append(link)
        resolver = self.make_resolver([entry("linked", "assets/linked/a.bin", data)])
        with self.assertRaises(ValueError) as cm:
            resolver.validate_assets(["linked"])
        self.assertIn("link", str(cm.exception).lower())

    def test_manifest_conflicts_and_identity_mismatch_rejected(self):
        data = b"x"
        write_asset(self.project, "assets/a.bin", data)
        cases = {
            "duplicate_id": [entry("alpha", "assets/a.bin", data), entry("alpha", "assets/a.bin", data)],
            "alias_conflict": [entry("alpha", "assets/a.bin", data, aliases=["beta"]),
                               entry("beta", "assets/a.bin", data)],
            "role_conflict": [entry("alpha", "assets/a.bin", data, role="main"),
                              entry("beta", "assets/a.bin", data, role="main")],
            "bad_kind": [entry("alpha", "assets/a.bin", data, kind="unknown_kind")],
            "bad_schema": [entry("alpha", "assets/a.bin", data)],
        }
        for label, entries in cases.items():
            with self.subTest(case=label):
                doc = registry_doc(entries)
                if label == "bad_schema":
                    doc["schema_version"] = PROJECT_ASSET_REGISTRY_SCHEMA_VERSION + 1
                path = write_registry(self.project, doc)
                with self.assertRaises(ValueError):
                    AssetManifest.from_file(path)
        path = write_registry(self.project, registry_doc([entry("alpha", "assets/a.bin", data)]))
        with self.assertRaises(ValueError) as cm:
            AssetManifest.from_file(path, expected_sha256="0" * 64)
        self.assertIn("identity changed", str(cm.exception))
        bad_root = registry_doc([entry("alpha", "assets/a.bin", data)], project_root=str(self.project))
        with self.assertRaises(ValueError):
            AssetManifest.from_file(write_registry(self.project, bad_root))
        bad_root_entry = entry("alpha", "assets/a.bin", data, asset_root=str(self.project))
        with self.assertRaises(ValueError):
            AssetManifest.from_file(write_registry(self.project, registry_doc([bad_root_entry])))

    def test_same_logical_id_multiple_versions_require_explicit_version(self):
        data_v1, data_v2 = b"version-one", b"version-two"
        write_asset(self.project, "assets/a_v1.bin", data_v1)
        write_asset(self.project, "assets/a_v2.bin", data_v2)
        entries = [
            entry("alpha", "assets/a_v1.bin", data_v1, version="v1", aliases=["alpha_v1"]),
            entry("alpha", "assets/a_v2.bin", data_v2, version="v2", aliases=["alpha_v2"]),
        ]
        resolver = self.make_resolver(entries)
        with self.assertRaises(ValueError) as cm:
            resolver.resolve("alpha")
        self.assertIn("version is required", str(cm.exception))
        self.assertEqual(resolver.resolve("alpha", version="v1").path.read_bytes(), data_v1)
        self.assertEqual(resolver.resolve("alpha", version="v2").path.read_bytes(), data_v2)
        self.assertEqual(resolver.resolve("alpha_v2").path.read_bytes(), data_v2)
        with self.assertRaises(ValueError):
            resolver.resolve("alpha", version="v3")
        with self.assertRaises(ValueError):
            resolver.resolve("alpha_v1", version="v2")
        with self.assertRaises(ValueError):
            AssetManifest.from_file(write_registry(self.project, registry_doc([
                entry("alpha", "assets/a_v1.bin", data_v1, version="v1"),
                entry("alpha", "assets/a_v1.bin", data_v1, version="v1"),
            ])))
        self.assertEqual(len(resolver.verified_assets()), 2)
        self.assertEqual(
            [(row["logical_id"], row["version"]) for row in resolver.access_records()],
            [("alpha", "v1"), ("alpha", "v2")])
        self.assertIn("alpha@v1", resolver.as_manifest()["assets"])
        self.assertIn("alpha@v2", resolver.as_manifest()["assets"])

    def test_version_kind_and_role_conflicts(self):
        data = b"x"
        write_asset(self.project, "assets/a.bin", data)
        resolver = self.make_resolver([entry("alpha", "assets/a.bin", data, role="main")])
        with self.assertRaises(ValueError):
            resolver.resolve("alpha", version="v2")
        with self.assertRaises(ValueError) as cm:
            resolver.resolve("alpha", expected_kind="furniture_asset")
        self.assertIn("kind mismatch", str(cm.exception))
        with self.assertRaises(ValueError):
            resolver.resolve_role("missing_role")
        with self.assertRaises(ValueError):
            resolver.resolve_role("main", expected_kind="human_template")

    def test_project_context_requires_explicit_trusted_roots_and_validates_env(self):
        with self.assertRaises(ValueError):
            resolve_project_context(None)
        with self.assertRaises(ValueError):
            resolve_project_context("relative/project")
        ctx = resolve_project_context(self.project, source_root=self.project, asset_root=self.project)
        self.assertTrue(ctx.project_identity["digest"])
        other = self.project.parent / "external"
        other.mkdir(parents=True)
        with mock.patch.dict(os.environ, {"AZIMUTH_ASSET_ROOT": str(other)}):
            with self.assertRaises(ValueError):
                resolve_project_context(self.project, source_root=self.project)
        with self.assertRaises(ValueError):
            resolve_project_context(self.project, source_root=other)
        with self.assertRaises(ValueError):
            resolve_project_context(self.project, source_root=self.project, run_root=other / "run")

    def test_real_registry_identity_and_legacy_compact_unified_aliases(self):
        registry = ROOT / "configs/assets/project_assets_v1.json"
        doc = json.loads(registry.read_text(encoding="utf-8"))
        manifest = AssetManifest.from_file(registry)
        self.assertEqual(len(manifest.entries), 72)
        self.assertEqual(len(manifest.bundles), 13)
        self.assertEqual(doc["registry_id"], PROJECT_ASSET_REGISTRY_ID)
        self.assertEqual(doc["registry_version"], PROJECT_ASSET_REGISTRY_VERSION)
        expected_aliases = {
            "human.neutral_template": "smplx_neutral_template",
            "smplx_neutral": "smplx_neutral_template",
            "unified_v1.external_neutral_template": "smplx_neutral_template",
            "furniture.chair": "chair_cad",
            "legacy_hard_chair": "chair_cad",
            "weights.expanded": "expanded_weights",
            "metadata.geometry_training": "geometry_training_manifest",
            "unified_v1/assets/decoder_30.pt": "unified_v1.decoder_30",
            "yolox_l.onnx": "unified_v1.yolox_l",
        }
        for alias, canonical in expected_aliases.items():
            self.assertIs(manifest.alias_map[alias], manifest.canonical_by_id[canonical], alias)
        self.assertEqual(manifest.role_map["neutral_template"].logical_id, "smplx_neutral_template")
        self.assertEqual(manifest.role_map["lower_encoder"].logical_id, "lower_encoder")
        self.assertEqual(manifest.role_map["geometry_training"].logical_id, "geometry_training_manifest")
        self.assertEqual(manifest.bundle_role_map["character.smplx_neutral"].logical_id, "character.smplx_neutral")
        self.assertEqual(manifest.bundle_role_map["furniture.legacy_hard_chair"].logical_id, "furniture.legacy_hard_chair")
        self.assertEqual(manifest.bundle_role_map["pose.seated_wave"].logical_id,
                         "interaction_pose.chair_side_panel_arm_dev.seated_wave")
        self.assertTrue(all(ref.asset_kind in ASSET_KINDS for ref in manifest.entries))
        self.assertTrue(all(ref.sha256 == ref.sha256.lower() and len(ref.sha256) == 64 for ref in manifest.entries))
        self.assertTrue(all(len(bundle.members) > 0 for bundle in manifest.bundles
                            if bundle.logical_id != "furniture.l5_sofa_holdout.sealed"))


class Asset2ACliAndLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp, self.project = make_project()
        self.case = self.project / "case"
        (self.case / "images").mkdir(parents=True)
        records = []
        for index, cid in enumerate(("cam_a", "cam_b", "cam_c")):
            Image.new("RGB", (64, 48), (index * 30, 10, 20)).save(self.case / "images" / f"{cid}.png")
            records.append({
                "id": cid, "image": f"images/{cid}.png", "width": 64, "height": 48,
                "K": [[50.0, 0.0, 32.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]],
                "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "t": [0.0, 0.0, 2.0], "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            })
        (self.case / "cameras.json").write_text(json.dumps(records), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_invalid_asset_cli_rejected_before_inference_and_records_failure(self):
        data = b"declared"
        rel = "assets/missing.bin"
        write_registry(self.project, registry_doc([entry("alpha", rel, data, role="neutral_template")]))
        logs = self.project / "logs"
        logs.mkdir()
        lock = logs / "run_assets.lock.json"
        out = self.project / "out_bad_asset"
        # A formal registry-mode run requires SourceRoot to match the loaded package source;
        # copy the package into the synthetic project so the source-root identity is truthful.
        shutil.copytree(SRC, self.project / "src")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.project / "src")
        env["PYTHONUTF8"] = "1"
        env.pop("AZIMUTH_ASSET_ROOT", None)
        proc = subprocess.run([
            PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded",
            "--case", str(self.case), "--destination", str(out),
            "--project-root", str(self.project), "--source-root", str(self.project),
            "--asset-registry", "configs/assets/project_registry.json",
            "--asset-lock", str(lock), "--run-id", "bad-asset",
        ], cwd=str(self.project.parent), env=env, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(out.exists())
        self.assertTrue(lock.is_file())
        record = json.loads(lock.read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["consumed_assets"], [])
        self.assertTrue(record["missing_or_invalid"])
        self.assertNotIn("{'model':", proc.stdout)

    def test_input_identity_is_limited_to_camera_and_view_inputs(self):
        cameras = self.case / "cameras.json"
        class View:
            camera_id = "cam_a"
            relative_path = "images/cam_a.png"
            file_sha256 = "a" * 64
            rgb_sha256 = "b" * 64
            width = 64
            height = 48
        class Bundle:
            identity_sha256 = "c" * 64
            views = (View(),)
        payload = collect_input_identity(self.case, Bundle())
        self.assertEqual(payload["cameras_json_sha256"], sha(cameras.read_bytes()))
        self.assertEqual(payload["bundle_identity_sha256"], "c" * 64)
        self.assertEqual(payload["views"][0]["relative_path"], "images/cam_a.png")
        self.assertNotIn("reference", json.dumps(payload).lower())
        self.assertNotIn("label", json.dumps(payload).lower())


if __name__ == "__main__":
    unittest.main()
