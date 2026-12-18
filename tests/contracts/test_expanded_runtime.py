import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prepare = load_module("prepare_expanded_replay", ROOT / "scripts/prepare_expanded_replay.py")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


class PrepareRejectFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3a_prep_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_asset_manifest(self, tmp_assets, entries):
        manifest = {"schema_version": 1, "assets": entries}
        path = self.tmp / "assets.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return path

    def entry(self, lid, rel, sha):
        return {
            "logical_id": lid, "path": rel, "expected_sha256": sha, "required": True,
            "role": "fixture", "tracked_in_git_expected": False, "notes": "fixture",
        }

    def test_missing_template_asset_rejected(self):
        empty = self.tmp / "empty_assets"
        empty.mkdir()
        prod = json.loads((ROOT / "configs/architecture/expanded_runtime_assets.json").read_text(encoding="utf-8"))
        with self.assertRaises(SystemExit) as cm:
            prepare.validate_asset_root(empty, prod)
        self.assertIn("missing registered asset", str(cm.exception))
        self.assertIn("SMPLX_NEUTRAL.npz", str(cm.exception))

    def test_missing_weight_asset_rejected(self):
        rel = "outputs/training/arm_observation_refinement_study/upper/weights.pt"
        dummy = "0" * 64
        manifest = {"assets": [self.entry("upper_encoder", rel, dummy)]}
        with self.assertRaises(SystemExit) as cm:
            prepare.validate_asset_root(self.tmp, manifest)
        self.assertIn("missing registered asset", str(cm.exception))
        self.assertIn(rel, str(cm.exception))

    def test_wrong_weight_hash_rejected(self):
        rel = "outputs/training/arm_observation_refinement_study/upper/weights.pt"
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"wrong")
        manifest = {"assets": [self.entry("upper_encoder", rel, "f" * 64)]}
        with self.assertRaises(SystemExit) as cm:
            prepare.validate_asset_root(self.tmp, manifest)
        self.assertIn("asset sha256 mismatch", str(cm.exception))

    def _binding_fixture(self, corrupt=None):
        # 8 synthetic files needed by the frozen selection/hash binding checks.
        files = {
            "outputs/training/combined_motion_study/results/expanded/weights.pt": b"expanded-w",
            "outputs/training/full_body_geometry_study/results/geometry/weights.pt": b"geometry-w",
            "outputs/training/arm_observation_refinement_study/upper/weights.pt": b"upper-w",
            "outputs/training/lower_body_material_contact_study/results/materials/weights.pt": b"lower-w",
            "outputs/training/combined_motion_study/results/decision.json": b'{"selected":"expanded"}',
        }
        files["outputs/training/combined_motion_study/results/expanded/training.json"] = json.dumps({"sha256": sha_bytes(files["outputs/training/combined_motion_study/results/expanded/weights.pt"])}).encode()
        files["outputs/training/combined_motion_study/results/outcome.json"] = json.dumps({"recommended": "expanded", "selected": "expanded", "decision_sha256": sha_bytes(files["outputs/training/combined_motion_study/results/decision.json"])}).encode()
        files["outputs/training/full_body_geometry_study/results/decision.json"] = b'{"selected":"geometry"}'
        files["outputs/training/full_body_geometry_study/results/geometry/training.json"] = json.dumps({
            "weights_sha256": sha_bytes(files["outputs/training/full_body_geometry_study/results/geometry/weights.pt"]),
            "encoder_sha256": sha_bytes(files["outputs/training/arm_observation_refinement_study/upper/weights.pt"]),
            "lower_encoder_sha256": sha_bytes(files["outputs/training/lower_body_material_contact_study/results/materials/weights.pt"]),
        }).encode()
        for rel, data in files.items():
            p = self.tmp / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        entries = [self.entry(f"a{i}", rel, sha_bytes(data)) for i, (rel, data) in enumerate(sorted(files.items()))]
        if corrupt == "decision":
            out_p = self.tmp / "outputs/training/combined_motion_study/results/outcome.json"
            obj = json.loads(out_p.read_text(encoding="utf-8"))
            obj["decision_sha256"] = "0" * 64
            out_p.write_text(json.dumps(obj), encoding="utf-8")
            for e in entries:
                if e["path"].endswith("results/outcome.json"):
                    e["expected_sha256"] = sha_bytes(out_p.read_bytes())
        return {"schema_version": 1, "assets": entries}

    def test_decision_outcome_mismatch_rejected(self):
        manifest = self._binding_fixture(corrupt="decision")
        with self.assertRaises(SystemExit) as cm:
            prepare.validate_asset_root(self.tmp, manifest)
        self.assertIn("outcome.decision_sha256 does not match decision.json", str(cm.exception))

    def test_matching_selection_bindings_pass(self):
        manifest = self._binding_fixture()
        assets, bindings = prepare.validate_asset_root(self.tmp, manifest)
        self.assertEqual(len(assets), 9)
        self.assertEqual(bindings["outcome_recommended"], "expanded")

    def test_missing_source_wiring_rejected(self):
        tmp_repo = self.tmp / "repo"
        tmp_repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=tmp_repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@example.invalid"], cwd=tmp_repo, check=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=tmp_repo, check=True)
        (tmp_repo / "code").mkdir()
        (tmp_repo / "code/good.py").write_text("x=1\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=tmp_repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "x"], cwd=tmp_repo, check=True)
        manifest = {"sources": [{"path": "code/missing_dependency.py", "worktree_sha256": "0" * 64, "lf_sha256": "0" * 64, "git_blob": "0" * 40}]}
        with self.assertRaises(SystemExit) as cm:
            prepare.validate_source_root(tmp_repo, manifest)
        self.assertIn("runtime source is not Git-tracked", str(cm.exception))


class DynamicTracerLeakFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3a_trace_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_trace(self, entry_text, case_dir=None):
        proj = self.tmp / "project"
        proj.mkdir(exist_ok=True)
        entry = proj / "entry.py"
        entry.write_text(entry_text, encoding="utf-8")
        case = case_dir or self.tmp / "case"
        case.mkdir(exist_ok=True)
        dest = self.tmp / "out_new"
        trace_dir = self.tmp / "trace"
        proc = subprocess.run(
            [PY, "-X", "utf8", "-B", str(ROOT / "scripts/trace_expanded.py"),
             "--project-root", str(proj), "--entry", "entry.py", "--case", str(case),
             "--destination", str(dest), "--trace-dir", str(trace_dir),
             "--group", "fixture", "--case-id", "fixture", "--run-id", "fixture"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        return trace_dir

    def test_reference_pose_label_read_is_flagged(self):
        case = self.tmp / "case"
        (case / "reference").mkdir(parents=True)
        (case / "reference/pose.npz").write_bytes(b"secret-reference")
        entry = "import sys\nfrom pathlib import Path\ncase=Path(sys.argv[2])\n(case/'reference/pose.npz').read_bytes()\n"
        trace_dir = self.run_trace(entry, case)
        ep = json.loads((trace_dir / "execution_paths.json").read_text(encoding="utf-8"))
        self.assertTrue(any(l.get("kind") == "suspicious_reference_or_label_read" for l in ep["leaks"]))

    def test_external_worktree_source_import_is_flagged(self):
        other = self.tmp / "other_worktree_source"
        other.mkdir()
        (other / "external_mod.py").write_text("VALUE = 42\n", encoding="utf-8")
        entry = f"import sys\nsys.path.insert(0, {str(other)!r})\nimport external_mod\n"
        trace_dir = self.run_trace(entry)
        dynamic = json.loads((trace_dir / "dynamic_imports.json").read_text(encoding="utf-8"))
        ep = json.loads((trace_dir / "execution_paths.json").read_text(encoding="utf-8"))
        self.assertTrue(any(e["module"] == "external_mod" for e in dynamic.get("external_imports", [])))
        self.assertTrue(any(l.get("kind") == "external_source_import" for l in ep["leaks"]))


class DecisionBranchFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refine_mod = load_module("r3a_refine_fixture", ROOT / "outputs/training/full_body_refinement_study/refine.py")

    def make_refiner(self, measure_fn, optimize_fn):
        r = object.__new__(self.refine_mod.Refiner)
        r.body = type("Body", (), {"model_to_chair": self.refine_mod.torch.tensor([1.0, 1.0, 1.0])})()
        r.measure = measure_fn
        r.optimize = optimize_fn
        return r

    @staticmethod
    def check(clear_flag=False, seat=1.0):
        return {
            "_clear": clear_flag,
            "ground_penetration_mm": 2.0 if not clear_flag else 0.0,
            "sampled_penetration_mm_by_component": {"seat": 1.0 if not clear_flag else 0.0},
            "seat_gap_mm": {"left": seat, "right": seat},
        }

    def run_refine(self, initial_clear, vertical_clear, image_clear, optimize_calls=None):
        mod = self.refine_mod
        calls = {"measure": 0}
        json_t = mod.torch.tensor(1.0)
        class DummyObs:
            weights = mod.torch.tensor([1.0])
        measure_seq = []
        def measure(pose, trans):
            calls["measure"] += 1
            if calls["measure"] == 1:
                return self.check(initial_clear), mod.torch.zeros(22, 3), mod.torch.zeros(22, 3)
            if calls["measure"] == 2:
                return self.check(vertical_clear), mod.torch.zeros(22, 3), mod.torch.zeros(22, 3)
            return self.check(image_clear), mod.torch.zeros(22, 3), mod.torch.zeros(22, 3)
        def optimize(q, t, moved, joints, obs, before):
            calls["optimize"] = calls.get("optimize", 0) + 1
            return q, moved
        r = self.make_refiner(measure, optimize)
        with mock.patch.object(mod, "clear", lambda c: c["_clear"]), \
             mock.patch.object(mod, "image_evidence", lambda tokens, joints: [DummyObs()]), \
             mock.patch.object(mod, "image_scores", lambda obs, joints: (json_t, json_t)), \
             mock.patch.object(mod, "within_motion_budget", lambda *a: True), \
             mock.patch.object(mod, "seat_gap", lambda c: c["seat_gap_mm"]["left"]):
            _pose, _trans, checks = mod.Refiner.refine(r, mod.torch.zeros(11), mod.torch.zeros(3), mod.torch.zeros(1, 2384))
            return checks, calls

    def test_unchanged_branch_fixture(self):
        checks, calls = self.run_refine(True, True, True)
        self.assertEqual(checks["method"], "unchanged")
        self.assertTrue(checks["collision_free"])
        self.assertNotIn("optimize", calls)

    def test_vertical_clearance_branch_fixture(self):
        checks, calls = self.run_refine(False, True, False)
        self.assertEqual(checks["method"], "vertical_clearance")
        self.assertEqual(calls.get("optimize"), 1)
        self.assertTrue(checks["collision_free"])

    def test_image_geometry_fit_branch_fixture(self):
        checks, calls = self.run_refine(False, False, True)
        self.assertEqual(checks["method"], "image_geometry_fit")
        self.assertTrue(checks["collision_free"])

    def test_unresolved_branch_fixture(self):
        checks, calls = self.run_refine(False, False, False)
        self.assertEqual(checks["method"], "unresolved")
        self.assertFalse(checks["collision_free"])


class PredictExitCodeFixtureTests(unittest.TestCase):
    def test_exit_code_follows_collision_free_and_seat_supported_is_separate(self):
        import types
        import torch
        module_name = "r3a_predict_fixture_entry"
        spec = importlib.util.spec_from_file_location(module_name, ROOT / "outputs/training/combined_motion_study/predict.py")
        mod = importlib.util.module_from_spec(spec)
        with tempfile.TemporaryDirectory(prefix="az_r3a_predict_") as td:
            tmp = Path(td)
            results = tmp / "results"
            results.mkdir()
            decision = results / "decision.json"
            decision.write_text('{"selected":"expanded"}', encoding="utf-8")
            (results / "outcome.json").write_text(json.dumps({"recommended": "expanded", "decision_sha256": sha_bytes(decision.read_bytes())}), encoding="utf-8")
            state = {"checks": None}
            class Base:
                @staticmethod
                def read(path):
                    return json.loads(Path(path).read_text(encoding="utf-8"))
            class FakeRefiner:
                def __init__(self):
                    self.model = None
                    self.normal = None
                def predict(self, case, output):
                    return state["checks"]
            fake_run = types.ModuleType("run_study")
            fake_run.PROJECT = tmp
            fake_run.RESULTS = results
            fake_run.Refiner = FakeRefiner
            fake_run.base = Base
            fake_run.digest = lambda p: sha_bytes(Path(p).read_bytes())
            fake_run.load_model = lambda name: (object(), {})
            saved = {k: sys.modules.get(k) for k in ("run_study", "torch")}
            old_argv = sys.argv[:]
            try:
                sys.modules["run_study"] = fake_run
                sys.modules["torch"] = torch
                spec.loader.exec_module(mod)
                for collision, seat, expected in ((True, True, 0), (True, False, 0), (False, True, 2), (False, False, 2)):
                    case = tmp / "case"
                    case.mkdir(exist_ok=True)
                    dest = tmp / f"out_{collision}_{seat}"
                    state["checks"] = {"collision_free": collision, "seat_supported": seat}
                    sys.argv = ["predict.py", "--case", str(case), "--destination", str(dest)]
                    with mock.patch.object(torch, "set_num_threads", lambda n: None), mock.patch.object(torch, "set_num_interop_threads", lambda n: None):
                        rc = mod.main()
                    self.assertEqual(rc, expected)
            finally:
                sys.argv = old_argv
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
