import hashlib
import importlib.util
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD_PATH = ROOT / "scripts" / "check_architecture.py"
spec = importlib.util.spec_from_file_location("check_architecture", GUARD_PATH)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def init_repo(files: dict[str, str]) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="az_arch_"))
    subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=tmp, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp, check=True)
    for rel, text in files.items():
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=tmp, check=True)
    return tmp


class ArchitectureGuardFixtures(unittest.TestCase):
    def tearDown(self):
        import shutil
        for attr in ("tmp",):
            p = getattr(self, attr, None)
            if p is not None:
                shutil.rmtree(p, ignore_errors=True)

    # --- dependency graph: legal / forbidden / cycle -----------------------
    def test_legal_dependency_graph_passes(self):
        edges = {"core": [], "camera": ["core"], "human": ["core"], "pipeline": ["camera", "human", "core"]}
        self.assertEqual(guard.check_graph(edges), [])

    def test_forbidden_dependency_edge_fails(self):
        edges = {"core": [], "perception": ["reconstruction"], "reconstruction": ["perception"]}
        failures = guard.check_graph(edges, forbidden_edges={("perception", "reconstruction")})
        self.assertTrue(any("forbidden dependency" in f for f in failures))
        self.assertTrue(any("cycle" in f for f in failures))

    def test_cycle_detection(self):
        cycles = guard.find_cycles({"a": ["b"], "b": ["c"], "c": ["a"], "d": []})
        self.assertEqual(len(cycles), 1)
        self.assertIn("a", cycles[0])

    def test_target_modules_ownership_and_legacy_directions(self):
        config = guard.load_json(ROOT / "configs/architecture/modules.json")
        self.assertEqual(guard.check_target_modules(config, ROOT), [])
        broken = json.loads(json.dumps(config))
        broken["modules"]["core"]["responsibilities"] = ""
        self.assertTrue(any("missing ownership field responsibilities" in f for f in guard.check_target_modules(broken, ROOT)))
        generic = json.loads(json.dumps(config))
        generic["modules"]["utils"] = dict(generic["modules"]["core"])
        self.assertTrue(any("forbidden generic" in f for f in guard.check_target_modules(generic, ROOT)))
        cycle = json.loads(json.dumps(config))
        cycle["modules"]["core"]["allowed_edges"] = ["human"]
        cycle["modules"]["human"]["allowed_edges"] = ["core"]
        failures = guard.check_target_modules(cycle, ROOT)
        self.assertTrue(any("forbidden direction core->human" in f for f in failures))
        self.assertTrue(any("dependency cycle" in f for f in failures))

    # --- forbidden references / hardcoded paths ----------------------------
    def test_legal_formal_source_reference(self):
        self.assertEqual(guard.find_forbidden_references("from azimuth.core import math\nx = 1\n"), [])

    def test_forbidden_formal_imports_and_hardcoded_paths(self):
        text = "from outputs.training.combined_motion_study.predict import run\nimport scoring\nPath('E:/Coding/personal/Azimuth')\n"
        kinds = {f["kind"] for f in guard.find_forbidden_references(text)}
        self.assertIn("forbidden_import", kinds)
        self.assertIn("machine_absolute_path", kinds)
        self.assertTrue(any(f["kind"] == "sys_path_mutation" for f in guard.find_forbidden_references("import sys\nsys.path.insert(0, 'x')\n")))
        tmp = init_repo({"src/azimuth/bad.py": "from outputs.training import predict\n", "src/azimuth/good.py": "from azimuth.core import math\n"})
        self.tmp = tmp
        failures = guard.scan_formal_sources(tmp, {"formal_source_roots": ["src"]})
        self.assertTrue(any("bad.py" in f for f in failures))
        self.assertFalse(any("good.py" in f for f in failures))

    def test_hardcoded_path_in_documentable_formal_source(self):
        text = "x = 'E:/Coding/personal/Azimuth/outputs/training/foo.py'\n"
        kinds = {f["kind"] for f in guard.find_forbidden_references(text)}
        self.assertIn("machine_absolute_path", kinds)
        self.assertIn("historical_outputs_reference", kinds)

    # --- historical outputs baseline --------------------------------------
    def test_outputs_baseline_pass_and_detect_new_replaced_and_changed(self):
        data_lf = "print('old')\n".encode()
        entry = {"path": "outputs/old.py", "sha256": hashlib.sha256(data_lf).hexdigest()}
        baseline = {"historical_outputs_python": {"entries": [entry]}, "legacy_hardcoded_path_files": [], "baseline_file_protection": {"protected_files": {}}}
        tmp = init_repo({"outputs/old.py": data_lf.decode()})
        self.tmp = tmp
        self.assertEqual(guard.check_outputs_python_baseline(tmp, baseline), [])
        # CRLF worktree bytes keep canonical LF content -> pass
        (tmp / "outputs/old.py").write_bytes(b"print('old')\r\n")
        self.assertEqual(guard.check_outputs_python_baseline(tmp, baseline), [])
        # content change -> fail
        (tmp / "outputs/old.py").write_bytes(b"print('changed')\n")
        fails = guard.check_outputs_python_baseline(tmp, baseline)
        self.assertTrue(any("content changed" in f for f in fails))
        # new tracked outputs python -> fail
        (tmp / "outputs/old.py").write_bytes(data_lf)
        subprocess.run(["git", "add", "outputs/old.py"], cwd=tmp, check=True)
        (tmp / "outputs/new.py").write_text("x=1\n", encoding="utf-8")
        subprocess.run(["git", "add", "outputs/new.py"], cwd=tmp, check=True)
        fails = guard.check_outputs_python_baseline(tmp, baseline)
        self.assertTrue(any("new tracked/visible Python under outputs" in f for f in fails))
        # delete old + add different file -> both missing and new detected
        (tmp / "outputs/old.py").unlink()
        subprocess.run(["git", "rm", "--cached", "outputs/old.py"], cwd=tmp, check=True)
        fails = guard.check_outputs_python_baseline(tmp, baseline)
        self.assertTrue(any("registered historical outputs Python missing" in f for f in fails))
        self.assertTrue(any("new tracked/visible Python under outputs" in f for f in fails))

    def test_historical_exception_file_modified(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_base_"))
        self.tmp = tmp
        path = tmp / "legacy_baseline.json"
        path.write_text('{"x":1}\n', encoding="utf-8")
        expected = guard.sha256_bytes(path.read_bytes())
        self.assertEqual(guard.check_baseline_integrity(path, expected), [])
        path.write_text('{"x":2}\n', encoding="utf-8")
        self.assertTrue(any("baseline sha256 changed" in f for f in guard.check_baseline_integrity(path, expected)))

    def test_protected_file_modified(self):
        tmp = init_repo({"research/frozen/file.py": "x = 1\n"})
        self.tmp = tmp
        data = (tmp / "research/frozen/file.py").read_bytes()
        baseline = {"baseline_file_protection": {"protected_files": {"research/frozen/file.py": {"sha256": hashlib.sha256(data).hexdigest()}}}}
        self.assertEqual(guard.check_protected_files(tmp, baseline), [])
        (tmp / "research/frozen/file.py").write_text("x = 2\n", encoding="utf-8")
        fails = guard.check_protected_files(tmp, baseline)
        self.assertTrue(any("protected file content changed" in f for f in fails))

    def test_hardcoded_outputs_debt_detection(self):
        tmp = init_repo({"outputs/legacy.py": "project = Path('E:/Coding/personal/Azimuth')\n"})
        self.tmp = tmp
        baseline = {"legacy_hardcoded_path_files": [{"path": "outputs/legacy.py"}]}
        self.assertEqual(guard.check_hardcoded_outputs_debt(tmp, baseline), [])
        # new unregistered hardcoded file
        (tmp / "outputs/new_bad.py").write_text("x = Path('E:/Coding/personal/Azimuth')\n", encoding="utf-8")
        subprocess.run(["git", "add", "outputs/new_bad.py"], cwd=tmp, check=True)
        fails = guard.check_hardcoded_outputs_debt(tmp, baseline)
        self.assertTrue(any("unregistered hardcoded" in f for f in fails))

    # --- documentation links/anchors and fixtures -------------------------
    def test_doc_json_links_and_anchors(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_doc_"))
        self.tmp = tmp
        (tmp / "docs").mkdir()
        (tmp / "docs/good.md").write_text("# 优秀标题\n\n## Sub Heading\n", encoding="utf-8")
        (tmp / "docs/ok.md").write_text("[same](good.md#优秀标题) [anchor](good.md#sub-heading) [file](good.md)\n", encoding="utf-8")
        visible = {"docs/good.md", "docs/ok.md"}
        self.assertEqual(guard.check_doc_links(tmp, visible), [])
        (tmp / "docs/bad.md").write_text("[bad](missing.md)\n[anchor](good.md#nope)\n", encoding="utf-8")
        visible.add("docs/bad.md")
        fails = guard.check_doc_links(tmp, visible)
        self.assertTrue(any("missing local link target missing.md" in f for f in fails))
        self.assertTrue(any("missing anchor #nope" in f for f in fails))

    def test_doc_machine_path_fixture(self):
        tmp = init_repo({"docs/bad.md": "see E:/Coding/personal/Azimuth and /Users/alice/project\n"})
        self.tmp = tmp
        fails = guard.check_docs_machine_paths(tmp)
        self.assertTrue(any("docs/bad.md" in f for f in fails))

    def test_development_rules_adoption(self):
        rules_path = ROOT / "docs" / "guides" / "development_rules.md"
        self.assertTrue(rules_path.is_file())
        rules = rules_path.read_text(encoding="utf-8")
        self.assertIn("已纳入仓库", rules)
        for number in range(1, 10):
            self.assertRegex(rules, rf"(?m)^## {number}\. ")
        self.assertIn("第 9 节作为变更交接模板的唯一来源", rules)
        agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("docs/guides/development_rules.md", agents)
        self.assertIn("按变更类型确定证据", agents)
        for rel in ("README.md", "SPEC.md", "architecture.md", "docs/overview/current_status.md", "docs/overview/roadmap.md"):
            self.assertIn("development_rules.md", (ROOT / rel).read_text(encoding="utf-8"), rel)

    def test_actual_repository_guard_passes(self):
        result = guard.run_checks(ROOT)
        self.assertEqual(result["overall"], "PASS", result)
        self.assertEqual(result["legacy_scan"]["checks"]["registered_outputs_python_count"], 403)


if __name__ == "__main__":
    unittest.main()
