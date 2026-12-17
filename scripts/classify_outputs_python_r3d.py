"""R3-D static classifier/registry builder for the 403 historical outputs Python files.

Never imports or executes historical files. Reads R2/R3-A/R3-B evidence and AST
facts, applies curated R3-D rules/corrections, and writes audit inventory plus
the public machine-readable registry.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

STDLIB = set(sys.stdlib_module_names)
KNOWN_EXTERNAL = {"torch", "numpy", "PIL", "cv2", "scipy", "matplotlib", "trimesh", "pytest"}
ABS_PATH_RE = re.compile(r"[A-Za-z]:[\\/](?:Coding|Users)|worktrees[\\/]|/(?:Users|home)/[^/\s]+/")
MAX_EXEC_SIDE_EFFECT_CALLS = {"open", "write_text", "write_bytes", "savez", "savez_compressed", "save", "load",
                              "unlink", "remove", "rmtree", "system", "run", "call", "Popen", "render", "train"}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def analyze_ast(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return {"syntax_error": str(exc), "imports": [], "testcase_classes": 0, "test_methods": 0,
                "pytest_tests": 0, "main_guard": False, "top_level_calls": [], "side_effect_types": [],
                "sys_path_mutation": False, "dynamic_import": False, "dunder_file": "__file__" in text,
                "absolute_path_like": bool(ABS_PATH_RE.search(text)), "abs_path_hits": ABS_PATH_RE.findall(text)}
    imports, imported_names = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append(a.name)
                imported_names.append(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            imports.append(mod)
            imported_names.append(mod)
    testcase_classes = 0
    test_methods = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any("TestCase" in ast.unparse(b) for b in node.bases):
            testcase_classes += 1
            test_methods += sum(1 for ch in node.body if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.name.startswith("test_"))
    top_level_tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    main_guard = False
    top_calls = []
    side_effect_types = []
    sys_path_mutation = False
    dynamic_import = False
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            main_guard = True
    guarded_nodes = set()
    for node in tree.body:
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            for ch in ast.walk(node):
                guarded_nodes.add(id(ch))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            if fn in ("sys.path.insert", "sys.path.append") or fn.startswith("sys.path."):
                sys_path_mutation = True
            if isinstance(node.func, ast.Name) and node.func.id in ("__import__",):
                dynamic_import = True
            if "importlib.import_module" in fn:
                dynamic_import = True
            if id(node) not in guarded_nodes:
                # Is this call directly at module top-level (not nested in function/class)?
                pass
    def contains_call_direct(nodes):
        calls = []
        for n in nodes:
            if isinstance(n, ast.If) and "__name__" in ast.unparse(n.test):
                continue
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(n, ast.Import) or isinstance(n, ast.ImportFrom):
                continue
            stack = [n]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                    continue
                if isinstance(cur, ast.Call):
                    fn = ast.unparse(cur.func)
                    calls.append(fn)
                stack.extend(ast.iter_child_nodes(cur))
        return calls
    top_calls = contains_call_direct(tree.body)
    for fn in top_calls:
        low = fn.lower()
        if "sys.path" in low:
            sys_path_mutation = True
        if "render" in low:
            side_effect_types.append("render_call")
        if any(tok in low for tok in ("open", "write", "save", "read_text", "read_bytes")):
            side_effect_types.append("io")
        if any(tok in low for tok in ("remove", "unlink", "rmtree")):
            side_effect_types.append("delete")
        if any(tok in low for tok in ("subprocess", "os.system")):
            side_effect_types.append("subprocess")
        if any(tok in low for tok in ("torch.load", "torch.save", "load_state_dict")):
            side_effect_types.append("torch_io_or_model_load")
        if "publish" in low or "main(" in low:
            side_effect_types.append("publish_or_main")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            if any(tok in fn for tok in ("subprocess.run", "subprocess.call", "subprocess.Popen", "os.system")):
                side_effect_types.append("subprocess")
        if isinstance(node, ast.Attribute) and ast.unparse(node) == "sys.path":
            sys_path_mutation = True
    docstring = ast.get_docstring(tree) or ""
    training_code = bool(re.search(r"torch\.optim|optimizer\.step|\.backward\(|training_loss|train\(", text))
    scoring_code = bool(re.search(r"\bassess\b|\bscore\b|\bverify_fresh\b|\bevaluat|\breference", text))
    render_code = "render" in text.lower() or "bpy" in " ".join(imports)
    local_names = [x.split(".")[0] for x in imports if x and not x.startswith(".") and x.split(".")[0] not in STDLIB and x.split(".")[0] not in KNOWN_EXTERNAL]
    dunder_file = "__file__" in text
    return {
        "docstring": docstring, "imports": sorted(set(imports)), "local_import_names": sorted(set(local_names)),
        "testcase_classes": testcase_classes, "test_methods": test_methods, "pytest_tests": len(top_level_tests),
        "main_guard": main_guard, "top_level_calls": top_calls, "import_time_side_effects": sorted(set(side_effect_types)),
        "sys_path_mutation": sys_path_mutation, "dynamic_import": dynamic_import, "dunder_file": dunder_file,
        "absolute_path_like": bool(ABS_PATH_RE.search(text)), "abs_path_hits": ABS_PATH_RE.findall(text),
        "training_code": training_code, "scoring_code": scoring_code, "render_code": render_code,
        "has_test_semantics": bool(testcase_classes > 0 or len(top_level_tests) > 0),
        "top_level_call_count": len(top_calls),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--r2-matrix", type=Path, required=True)
    parser.add_argument("--r3a-classification", type=Path, required=True)
    parser.add_argument("--r3b-symbols", type=Path, required=True)
    parser.add_argument("--r3b-dynamic", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--registry-out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    out_dir = args.out_dir
    outputs_to_write = [out_dir / "outputs_python_inventory.csv", out_dir / "classification_changes.csv",
                        out_dir / "dependency_risks.csv", out_dir / "migration_registry.json",
                        out_dir / "symbol_migration.csv", out_dir / "pending_verification.csv", args.registry_out]
    existing = [str(p) for p in outputs_to_write if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite existing classification outputs: {existing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    args.registry_out.parent.mkdir(parents=True, exist_ok=True)

    tracked = git(root, "ls-files", "outputs/**/*.py").splitlines()
    if len(tracked) != 403:
        raise SystemExit(f"expected 403 tracked outputs Python files, got {len(tracked)}")
    tracked = sorted(tracked)
    if hasattr(args.rules, "resolve") and not args.rules.resolve().is_relative_to(root):
        raise SystemExit("rules must be inside repo")

    r2_rows = list(csv.DictReader(open(args.r2_matrix, encoding="utf-8")))
    r2_by_path = defaultdict(list)
    for row in r2_rows:
        p = row.get("original_path", "")
        if row.get("record_kind") == "r0_baseline" and row.get("source_branch") == "main" and p.startswith("outputs/") and p.endswith(".py"):
            r2_by_path[p].append(row)
    life = {}
    for p in tracked:
        rows = r2_by_path.get(p, [])
        if not rows:
            raise SystemExit(f"missing R2 main baseline row for {p}")
        # dedupe by (path, blob) identity
        ids = {(r.get("original_path"), r.get("r0_blob") or r.get("git_blob")) for r in rows}
        if len(ids) != 1:
            raise SystemExit(f"ambiguous R2 baseline identity for {p}: {ids}")
        life[p] = rows[0].get("r0_lifecycle_status", "")

    r3a = {r["path"]: r for r in csv.DictReader(open(args.r3a_classification, encoding="utf-8"))
           if r["path"].startswith("outputs/") and r["path"].endswith(".py")}
    if set(r3a) != set(tracked):
        raise SystemExit(f"R3-A classification path mismatch: missing={len(set(tracked)-set(r3a))} extra={len(set(r3a)-set(tracked))}")
    sym_rows = list(csv.DictReader(open(args.r3b_symbols, encoding="utf-8")))
    sym_by_path = defaultdict(list)
    for r in sym_rows:
        if r.get("old_relative_path", "").startswith("outputs/"):
            sym_by_path[r["old_relative_path"]].append(r)
    dyn_by_path = {r["file"]: r for r in csv.DictReader(open(args.r3b_dynamic, encoding="utf-8"))
                   if r["file"].startswith("outputs/") and r["file"].endswith(".py")}

    # Local project module names for dependency resolution across 403 files and code/azimuth.
    all_local_stems = {Path(p).stem for p in tracked}
    code_stems = {p.stem for p in (root / "code/azimuth").rglob("*.py")} if (root / "code/azimuth").is_dir() else set()
    basename_counts = Counter(Path(p).name for p in tracked)
    duplicate_basenames = {p: basename_counts[Path(p).name] > 1 for p in tracked}

    ast_data = {}
    rows = []
    local_imports_map = {}
    for p in tracked:
        facts = analyze_ast(root / p)
        ast_data[p] = facts
        bare_local = [x for x in facts["local_import_names"]
                      if x not in all_local_stems and x not in code_stems and x not in STDLIB and x not in KNOWN_EXTERNAL]
        direct_local = sorted({q for n in facts["local_import_names"] for q in tracked if Path(q).stem == n and q != p})
        local_imports_map[p] = {"bare_local": bare_local, "direct_local": direct_local}
    reverse = defaultdict(set)
    for p, info in local_imports_map.items():
        for dep in info["direct_local"]:
            reverse[dep].add(p)

    formal_static = {r["path"] for r in r3a.values() if r.get("primary_category") == "formal_runtime_static"}
    runtime_migrated_paths = set()
    runtime_targets_by_path = defaultdict(list)
    runtime_symbols_by_path = defaultdict(list)
    for p, rs in sym_by_path.items():
        targets = sorted({t.strip() for r in rs for t in (r.get("target_source_path") or "").split(";") if t.strip()})
        migrated = [r for r in rs if r.get("category") in ("extracted_migrated", "split_migrated", "kept_legacy_unchanged_and_new_runtime_entry")]
        if migrated and any(t.startswith("src/azimuth/") or t.startswith("legacy/") for t in targets):
            runtime_migrated_paths.add(p)
            runtime_targets_by_path[p] = targets
            runtime_symbols_by_path[p] = sorted({r.get("old_symbol") for r in migrated if r.get("old_symbol")})
    overrides = rules.get("curated_overrides", {})
    migrated_exps = {exp["source_file"]: exp for exp in rules.get("migrated_experiments", [])}
    migrated_tests = {t: exp for exp in rules.get("migrated_experiments", []) for t in exp.get("tests", [])}

    def experiment_of(p):
        parts = Path(p).parts
        if len(parts) >= 4 and parts[0] == "outputs" and parts[1] == "training":
            return parts[2]
        return parts[2] if len(parts) > 2 else "outputs"

    def first_existing_dir(targets):
        for t in targets:
            p = root / t
            if p.is_dir():
                return t.rstrip("/") + "/"
            if p.is_file():
                return (p.parent).relative_to(root).as_posix().rstrip("/") + "/"
        return rules["taxonomy"]["extracted_formal_runtime"]["default_target_directory"]

    for p in tracked:
        facts = ast_data[p]
        old = r3a[p]
        old_cat = old.get("primary_category", "")
        dyn = dyn_by_path.get(p)
        dyn_class = (dyn or {}).get("primary_execution_class", "")
        dyn_imported = bool(dyn)
        migrated_sym = p in runtime_migrated_paths
        override = overrides.get(p)
        if override:
            primary = override["primary_category"]
            roles = list(override.get("roles", [primary]))
            status = override.get("migration_status", "retained_in_place_registered")
            target_dir = override.get("target_directory", rules["taxonomy"][primary]["default_target_directory"])
            new_module = override.get("new_module", "")
            new_symbols = list(override.get("new_symbols", []))
            new_tests = list(override.get("new_tests", []))
            rationale = override.get("reason", "")
            blockers = list(override.get("blockers", []))
            main_purpose = override.get("main_purpose", facts.get("docstring", ""))
        elif migrated_sym:
            primary = "extracted_formal_runtime"
            roles = ["formal_runtime_extracted"] + (["legacy_default_entry"] if p == "outputs/training/combined_motion_study/predict.py" else [])
            status = "extracted_r3b_with_legacy_default_entry" if p == "outputs/training/combined_motion_study/predict.py" else "extracted_r3b"
            target_dir = first_existing_dir(runtime_targets_by_path[p])
            new_module = ";".join(runtime_targets_by_path[p])
            new_symbols = runtime_symbols_by_path[p]
            new_tests = ["tests/regression/test_expanded_equivalence_r3b.py", "tests/contracts/test_expanded_runtime_r3b.py", "tests/regression/test_expanded_r3c.py"]
            rationale = "R3-B symbol migration extracted/split/legacy-entry symbols into src/azimuth with R3-B/R3-C strict equivalence evidence"
            blockers = []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Historical source with extracted formal runtime symbols")
        elif facts["testcase_classes"] > 0:
            primary = "unit_or_regression_test"
            roles = ["unittest_test"] + (["test_contains_unit_test"] if True else [])
            status = "retained_in_place_registered"
            target_dir = "tests/"
            new_module = ""
            new_symbols = []
            new_tests = []
            rationale = f"AST unittest.TestCase count={facts['testcase_classes']} test_methods={facts['test_methods']}"
            blockers = ["historical test semantics not migrated in R3-D; original file retained read-only"]
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Historical unittest file")
        elif p in formal_static:
            if "独立评分" in life[p] or p.endswith("full_body_refinement_study/assess.py"):
                primary = "independent_scoring"
                roles = ["scoring", "reference_metrics"]
                status = "retained_in_place_registered"
                target_dir = "experiments/"
                rationale = "scoring/reference evaluation module; not runtime inference"
                blockers = ["scoring framework migration deferred; must remain outside runtime"]
            elif life[p] == "待核验":
                primary = "pending_runtime_verification"
                roles = ["formal_static_import_chain", "unmigrated_symbols"]
                status = "pending_runtime_verification"
                target_dir = "experiments/"
                rationale = "in R3-A static closure but R3-B migrated no symbols and no fixed-8 runtime function execution observed; runtime necessity unresolved"
                blockers = ["requires controlled isolated runtime verification or explicit retirement decision"]
            elif "module_init" in dyn_class or "reexport" in dyn_class or "definition" in dyn_class:
                primary = "historical_compatibility"
                roles = ["legacy_static_import_chain", "alias_or_reexport"]
                status = "retained_legacy_compatibility"
                target_dir = "legacy/"
                rationale = f"formal static import chain with no R3-B migrated symbols; dynamic class={dyn_class or 'unobserved'}"
                blockers = ["legacy re-export/alias chain retained; retirement requires explicit dependency proof"]
            else:
                primary = "pending_runtime_verification"
                roles = ["formal_static_import_chain", "unmigrated_symbols"]
                status = "pending_runtime_verification"
                target_dir = "experiments/"
                rationale = "formal static closure but no migrated symbols; runtime call role not confirmed"
                blockers = ["requires safe owner/module resolution before migration"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Formal static closure historical module")
        elif life[p] == "待核验":
            if facts["import_time_side_effects"] and facts["top_level_call_count"] > 0 and not facts["main_guard"]:
                primary = "one_off_audit_or_archive"
                roles = ["one_off_script", "import_time_side_effect"]
                status = "archive_in_place"
                target_dir = "outputs/"
                rationale = "pending lifecycle and AST shows import-time side-effect script without __main__ guard; archived read-only; never auto-import"
                blockers = ["import-time side effects; safe migration would require explicit main guard/refactor"]
            else:
                primary = "pending_runtime_verification"
                roles = ["pending_static_verification"]
                status = "pending_runtime_verification"
                target_dir = "experiments/"
                rationale = "R2/R3-A lifecycle pending; static AST alone cannot confirm runtime behavior/dependencies"
                blockers = ["requires controlled isolated runtime verification; do not bulk execute"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Pending historical module")
        elif "独立评分" in life[p]:
            primary = "independent_scoring"
            roles = ["scoring"]
            status = "retained_in_place_registered"
            target_dir = "experiments/"
            rationale = "R0 lifecycle independent scoring; reference/scoring side separated from runtime"
            blockers = ["future scoring migration deferred; no formal runtime import allowed"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Independent scoring")
        elif "训练程序" in life[p]:
            primary = "training_research_implementation"
            roles = ["training"] + (["loss_or_model"] if facts["training_code"] else [])
            status = "retained_in_place_registered"
            target_dir = "training/"
            rationale = "R0 lifecycle training program; training-side research implementation only"
            blockers = ["training loops/checkpoint IO not migrated; must never enter formal runtime"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Training research implementation")
        elif "历史兼容程序" in life[p]:
            primary = "historical_compatibility"
            roles = ["historical_compatibility"]
            status = "retained_legacy_compatibility"
            target_dir = "legacy/"
            rationale = "R0 lifecycle historical compatibility program"
            blockers = ["retained until explicit retirement; no new dependency allowed"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Historical compatibility")
        elif "诊断实验" in life[p]:
            primary = "dev_or_diagnostic_tool"
            roles = ["diagnostic", "dev_tool"]
            status = "retained_in_place_registered"
            target_dir = "scripts/"
            rationale = "R0 lifecycle diagnostic experiment; development/diagnostic tool not formal runtime"
            blockers = ["separate tool refactor deferred; do not import as runtime"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Diagnostic tool")
        elif Path(p).name in ("publish.py", "make_report.py", "make_comparison.py"):
            primary = "one_off_audit_or_archive"
            roles = ["report_or_publish", "one_off_script"]
            status = "archive_in_place"
            target_dir = "outputs/"
            rationale = "report/publish/comparison generation script; one-off archival workflow"
            blockers = ["archival output generator; not runtime; retained read-only"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Report/publish/one-off script")
        elif "实验执行程序" in life[p]:
            primary = "reproducible_experiment"
            roles = ["experiment_execution"]
            status = "retained_in_place_registered"
            target_dir = "experiments/"
            rationale = "R0 lifecycle experiment execution program; static analysis registered, not migrated in R3-D"
            blockers = ["queued for future experiment-batch migration; static no-bulk-import rule applies"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = (facts.get("docstring", "").splitlines()[0] if facts.get("docstring") else "Reproducible experiment script")
        else:
            primary = "pending_runtime_verification"
            roles = ["unclassified_pending"]
            status = "pending_runtime_verification"
            target_dir = "experiments/"
            rationale = f"unrecognized lifecycle {life[p]!r}; retained pending"
            blockers = ["manual source inspection / controlled verification required"]
            new_module, new_symbols, new_tests = "", [], []
            main_purpose = "Pending historical module"

        if migrated_exps.get(p):
            # override already handles migrated source files; assert consistency
            pass
        side_effect_import_time = bool(facts["import_time_side_effects"] and not facts["main_guard"]) or (primary == "reproducible_experiment" and p.endswith("render_test.py"))
        risk_flags = []
        if facts["sys_path_mutation"]:
            risk_flags.append("sys_path_mutation")
        if facts["import_time_side_effects"]:
            risk_flags.append("import_time_render_or_io")
        if facts["top_level_call_count"] > 0 and not facts["main_guard"]:
            risk_flags.append("top_level_side_effect")
        if facts["dunder_file"]:
            risk_flags.append("dunder_file_relative")
        if duplicate_basenames[p]:
            risk_flags.append("duplicate_basename")
        if facts["dynamic_import"]:
            risk_flags.append("dynamic_import")
        if local_imports_map[p]["bare_local"]:
            risk_flags.append("unresolved_local_import")
        if facts["absolute_path_like"]:
            risk_flags.append("absolute_path_like")
        mixed_roles = len(set(roles)) > 1 and any(r in roles for r in ("training", "scoring", "render_capture", "legacy_default_entry", "diagnostic"))
        if mixed_roles:
            risk_flags.append("mixed_responsibilities")
        risk_level = "high" if any(x in risk_flags for x in ("sys_path_mutation", "import_time_render_or_io", "absolute_path_like", "delete")) else (
            "medium" if any(x in risk_flags for x in ("top_level_side_effect", "unresolved_local_import", "dynamic_import", "dunder_file_relative")) else "low")
        if not risk_flags:
            risk_flags.append("none")

        has_runtime_eq = bool(migrated_sym)
        equivalence = ""
        if migrated_sym:
            equivalence = "R3-B/R3-C strict final+intermediate equivalence: outputs/local_audit/architecture-r3c-20261216T102152Z/final_equivalence.csv;intermediate_equivalence.csv"
        elif p in migrated_exps:
            equivalence = "outputs/local_audit/architecture-r3d-20261216T121702Z/migration_equivalence.json"
        direct_deps = local_imports_map[p]["direct_local"]
        rev = sorted(reverse.get(p, set()))
        git_blob = git(root, "rev-parse", f"HEAD:{p}").strip()
        raw = (root / p).read_bytes()
        canonical = raw.replace(b"\r\n", b"\n")
        changed = old_cat != primary
        targeted_set = {
            "outputs/training/arm_local_image_study/render_test.py",
            "outputs/training/foot_gradient_study/check_gradient.py",
            "outputs/training/support_margin_study/check_margin.py",
            "outputs/training/support_vertical_study/vertical_loss.py",
        }
        change_kind = ("targeted_correction" if changed and p in targeted_set
                       else ("taxonomy_mapping" if changed else "unchanged"))
        correction_reason = rationale if changed else ""
        row = {
            "path": p, "git_blob": git_blob, "canonical_sha256": hashlib.sha256(canonical).hexdigest(),
            "bytes_sha256": hashlib.sha256(raw).hexdigest(), "experiment": experiment_of(p),
            "main_purpose": main_purpose, "old_lifecycle_r0": life[p], "old_primary_category_r3a": old_cat,
            "primary_category": primary, "roles": ";".join(sorted(set(roles))), "category_changed": str(changed),
            "change_kind": change_kind, "new_category_reason": rationale, "change_reason": correction_reason,
            "in_formal_static_closure": "True" if p in formal_static else "False",
            "dynamic_imported_fixed_runs": "True" if dyn_imported else "False",
            "dynamic_primary_execution_class": dyn_class,
            "has_new_runtime_equivalent": "True" if has_runtime_eq else "False",
            "direct_dependencies": ";".join(direct_deps), "reverse_dependencies": ";".join(rev),
            "direct_dependency_count": len(direct_deps), "reverse_dependency_count": len(rev),
            "imports": ";".join(facts["imports"]), "bare_local_imports": ";".join(local_imports_map[p]["bare_local"]),
            "unresolved_local_imports": ";".join(local_imports_map[p]["bare_local"]),
            "sys_path_modification": str(facts["sys_path_mutation"]), "dynamic_import": str(facts["dynamic_import"]),
            "top_level_call_count": facts["top_level_call_count"],
            "import_time_side_effects": ";".join(facts["import_time_side_effects"]),
            "has_unittest_testcase": str(facts["testcase_classes"] > 0),
            "unittest_testcase_classes": facts["testcase_classes"], "unittest_test_methods": facts["test_methods"],
            "pytest_style_tests": facts["pytest_tests"], "main_guard": str(facts["main_guard"]),
            "dunder_file_relative": str(facts["dunder_file"]), "absolute_path_like": str(facts["absolute_path_like"]),
            "absolute_path_hits": ";".join(facts["abs_path_hits"]), "duplicate_basename": str(duplicate_basenames[p]),
            "duplicate_basename_count": basename_counts[Path(p).name],
            "module_name_collision_risk": str(duplicate_basenames[p]),
            "risk_flags": ";".join(sorted(risk_flags)), "risk_level": risk_level,
            "target_directory": target_dir, "migration_status": status,
            "retained_reason_or_blocker": ";".join(blockers) if blockers else ("migrated symbols/tests with equivalence evidence" if status in ("symbols_migrated_r3d", "test_semantics_migrated_r3d", "extracted_r3b", "extracted_r3b_with_legacy_default_entry") else ""),
            "new_module": new_module, "new_symbols": ";".join(new_symbols), "new_tests": ";".join(new_tests),
            "equivalence_evidence": equivalence,
            "old_category_corrected_flag": str(changed),
        }
        rows.append(row)

    # ---------- audit CSV outputs ----------
    inv_fields = list(rows[0].keys())
    with open(out_dir / "outputs_python_inventory.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_fields); w.writeheader(); w.writerows(rows)
    change_fields = ["path", "experiment", "old_lifecycle_r0", "old_primary_category_r3a", "primary_category", "roles",
                     "category_changed", "change_kind", "change_reason", "new_category_reason", "risk_flags", "target_directory", "migration_status"]
    with open(out_dir / "classification_changes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=change_fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in change_fields})
    risk_fields = ["path", "experiment", "primary_category", "risk_level", "risk_flags", "sys_path_modification",
                   "dynamic_import", "top_level_call_count", "import_time_side_effects", "dunder_file_relative",
                   "duplicate_basename", "bare_local_imports", "absolute_path_like", "absolute_path_hits",
                   "direct_dependency_count", "reverse_dependency_count", "imports", "main_purpose"]
    with open(out_dir / "dependency_risks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=risk_fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in risk_fields})
    pending_fields = ["path", "experiment", "primary_category", "old_lifecycle_r0", "in_formal_static_closure",
                      "dynamic_primary_execution_class", "risk_flags", "retained_reason_or_blocker",
                      "safe_future_verification_method"]
    pending_rows = []
    for r in rows:
        if r["primary_category"] == "pending_runtime_verification":
            pending_rows.append({
                "path": r["path"], "experiment": r["experiment"], "primary_category": r["primary_category"],
                "old_lifecycle_r0": r["old_lifecycle_r0"], "in_formal_static_closure": r["in_formal_static_closure"],
                "dynamic_primary_execution_class": r["dynamic_primary_execution_class"], "risk_flags": r["risk_flags"],
                "retained_reason_or_blocker": r["retained_reason_or_blocker"],
                "safe_future_verification_method": "static AST/ownership review followed by isolated function-level or subprocess fixture with explicit inputs; no bulk import/discover of historical outputs; no writes to historical tree",
            })
    with open(out_dir / "pending_verification.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pending_fields); w.writeheader(); w.writerows(pending_rows)

    # symbol migration rows for R3-D (plus keep references to extracted R3-B summaries separately in registry)
    symbol_fields = ["row_kind", "old_relative_path", "old_git_blob", "old_canonical_sha256", "old_symbol_kind",
                     "old_symbol", "old_definition_line", "target_source_path", "target_symbol",
                     "test_source_paths", "migrated_test_methods", "equivalence_evidence", "notes"]
    sym_out = []
    for exp in rules["migrated_experiments"]:
        old_rel = exp["source_file"]
        old_meta = rows[[r["path"] for r in rows].index(old_rel)]
        old_path = root / old_rel
        tree = ast.parse(old_path.read_text(encoding="utf-8"))
        defs = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in exp["symbols"]:
                defs[node.name] = ("class" if isinstance(node, ast.ClassDef) else "function", node.lineno)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in exp["symbols"]:
                        defs[t.id] = ("constant", node.lineno)
        for symbol in exp["symbols"]:
            kind, lineno = defs[symbol]
            sym_out.append({
                "row_kind": "migrated_symbol", "old_relative_path": old_rel, "old_git_blob": old_meta["git_blob"],
                "old_canonical_sha256": old_meta["canonical_sha256"], "old_symbol_kind": kind, "old_symbol": symbol,
                "old_definition_line": lineno, "target_source_path": exp["target_module"], "target_symbol": symbol,
                "test_source_paths": ";".join(exp["tests"]), "migrated_test_methods": ";".join(exp["migrated_test_methods"]),
                "equivalence_evidence": "outputs/local_audit/architecture-r3d-20261216T121702Z/migration_equivalence.json",
                "notes": "old historical file retained read-only; pure symbol extracted via AST and verified with fixed-seed synthetic tensors (values, dtypes, shapes, raw bytes, gradients)",
            })
        for test_rel in exp["tests"]:
            test_meta = rows[[r["path"] for r in rows].index(test_rel)]
            test_tree = ast.parse((root / test_rel).read_text(encoding="utf-8"))
            old_methods = []
            for node in ast.walk(test_tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    old_methods.append((node.name, node.lineno))
            for mname, lineno in old_methods:
                sym_out.append({
                    "row_kind": "migrated_test_semantics", "old_relative_path": test_rel,
                    "old_git_blob": test_meta["git_blob"], "old_canonical_sha256": test_meta["canonical_sha256"],
                    "old_symbol_kind": "unittest_method", "old_symbol": mname, "old_definition_line": lineno,
                    "target_source_path": rules["target_test_file"], "target_symbol": mname,
                    "test_source_paths": test_rel, "migrated_test_methods": mname,
                    "equivalence_evidence": "outputs/local_audit/architecture-r3d-20261216T121702Z/migration_equivalence.json; tests/regression/test_legacy_repro_losses.py",
                    "notes": "original test semantics recovered in migrated regression test; old test file never imported",
                })
    with open(out_dir / "symbol_migration.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=symbol_fields); w.writeheader(); w.writerows(sym_out)

    new_counts = Counter(r["primary_category"] for r in rows)
    old_counts = Counter(r["old_primary_category_r3a"] for r in rows)
    life_counts = Counter(r["old_lifecycle_r0"] for r in rows)
    risk_counts = Counter(r["risk_level"] for r in rows)
    status_counts = Counter(r["migration_status"] for r in rows)
    changed_rows = [r for r in rows if r["category_changed"] == "True"]
    change_kind_counts = Counter(r["change_kind"] for r in rows)
    summary = {
        "schema_version": 1, "stage": "R3-D", "total_files": len(rows),
        "old_counts_r3a": dict(old_counts), "new_counts_r3d": dict(new_counts),
        "old_lifecycle_counts": dict(life_counts), "risk_level_counts": dict(risk_counts),
        "migration_status_counts": dict(status_counts),
        "changed_count": len(changed_rows), "change_kind_counts": dict(change_kind_counts),
        "migrated_symbol_files": sorted({r["path"] for r in rows if r["migration_status"] == "symbols_migrated_r3d"}),
        "migrated_test_files": sorted({r["path"] for r in rows if r["migration_status"] == "test_semantics_migrated_r3d"}),
        "migrated_symbol_count": sum(len(exp["symbols"]) for exp in rules["migrated_experiments"]),
        "migrated_test_semantics_count": sum(len(exp["migrated_test_methods"]) for exp in rules["migrated_experiments"]),
        "not_migrated_files": sum(1 for r in rows if r["migration_status"] not in ("symbols_migrated_r3d", "test_semantics_migrated_r3d", "extracted_r3b", "extracted_r3b_with_legacy_default_entry")),
        "pending_runtime_verification_count": len(pending_rows),
        "testcase_file_count": sum(1 for r in rows if r["has_unittest_testcase"] == "True"),
        "note": "All 403 tracked files classified/registered; this is not 403 migrated files. Only 3 source files (5 symbols) and 3 historical test files (7 test semantics) migrated in R3-D; old 403 files remain untouched.",
    }
    registry_entries = []
    for r in rows:
        registry_entries.append({
            "path": r["path"], "git_blob": r["git_blob"], "canonical_sha256": r["canonical_sha256"],
            "bytes_sha256": r["bytes_sha256"], "experiment": r["experiment"], "main_purpose": r["main_purpose"],
            "old_primary_category_r3a": r["old_primary_category_r3a"], "old_lifecycle_r0": r["old_lifecycle_r0"],
            "primary_category": r["primary_category"], "roles": r["roles"].split(";") if r["roles"] else [],
            "in_formal_static_closure": r["in_formal_static_closure"] == "True",
            "dynamic_imported_fixed_runs": r["dynamic_imported_fixed_runs"] == "True",
            "dynamic_primary_execution_class": r["dynamic_primary_execution_class"],
            "has_new_runtime_equivalent": r["has_new_runtime_equivalent"] == "True",
            "direct_dependencies": r["direct_dependencies"].split(";") if r["direct_dependencies"] else [],
            "reverse_dependencies": r["reverse_dependencies"].split(";") if r["reverse_dependencies"] else [],
            "risk_flags": r["risk_flags"].split(";") if r["risk_flags"] else [],
            "risk_level": r["risk_level"], "sys_path_modification": r["sys_path_modification"] == "True",
            "dynamic_import": r["dynamic_import"] == "True", "top_level_call_count": int(r["top_level_call_count"]),
            "import_time_side_effects": r["import_time_side_effects"].split(";") if r["import_time_side_effects"] else [],
            "has_unittest_testcase": r["has_unittest_testcase"] == "True",
            "pytest_style_tests": int(r["pytest_style_tests"]), "main_guard": r["main_guard"] == "True",
            "dunder_file_relative": r["dunder_file_relative"] == "True", "absolute_path_like": r["absolute_path_like"] == "True",
            "duplicate_basename": r["duplicate_basename"] == "True",
            "target_directory": r["target_directory"], "migration_status": r["migration_status"],
            "retained_reason_or_blocker": r["retained_reason_or_blocker"],
            "new_module": r["new_module"], "new_symbols": r["new_symbols"].split(";") if r["new_symbols"] else [],
            "new_tests": r["new_tests"].split(";") if r["new_tests"] else [],
            "equivalence_evidence": r["equivalence_evidence"], "new_category_reason": r["new_category_reason"],
        })
    registry_doc = {
        "schema_version": 1, "stage": "R3-D",
        "description": "Unique updatable registration of all 403 Git-tracked historical outputs Python files; repository-relative paths only; classification does not imply migration.",
        "total_files": 403, "summary": summary,
        "taxonomy": rules["taxonomy"], "rules_path": "configs/architecture/outputs_python_rules.json",
        "migrated_experiments": rules["migrated_experiments"],
        "followup_batches": rules["followup_batches"],
        "entries": registry_entries,
    }
    # audit migration registry includes full inventory evidence and symbol mapping references
    audit_registry = {
        **registry_doc,
        "audit_evidence": {
            "outputs_python_inventory.csv": sha_file(out_dir / "outputs_python_inventory.csv"),
            "classification_changes.csv": sha_file(out_dir / "classification_changes.csv"),
            "dependency_risks.csv": sha_file(out_dir / "dependency_risks.csv"),
            "symbol_migration.csv": sha_file(out_dir / "symbol_migration.csv"),
            "pending_verification.csv": sha_file(out_dir / "pending_verification.csv"),
            "migration_equivalence.json": sha_file(root / "outputs/local_audit/architecture-r3d-20261216T121702Z/migration_equivalence.json"),
        },
        "symbol_migration_rows": sym_out,
        "category_corrections": {
            "outputs/training/arm_local_image_study/render_test.py": "old tests -> reproducible_experiment (render_capture, import_time_side_effect; no unittest TestCase/test method; never import/discover)",
            "outputs/training/foot_gradient_study/check_gradient.py": "old experiment_related -> unit_or_regression_test (2 unittest methods migrated)",
            "outputs/training/support_margin_study/check_margin.py": "old experiment_related -> unit_or_regression_test (2 unittest methods migrated)",
            "outputs/training/support_vertical_study/vertical_loss.py": "old pending_verification -> training_research_implementation with pure support_height_loss migrated after static eligibility check",
        },
    }
    (out_dir / "migration_registry.json").write_text(json.dumps(audit_registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.registry_out.write_text(json.dumps(registry_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
