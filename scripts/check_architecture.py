"""Static architecture guard for Azimuth R2 foundation.

Checks the target module registry/DAG, forbidden references in formal sources,
the exact 403 historical outputs Python baseline, protected files, historical
exceptions integrity, documentation links/anchors, and machine-specific paths.
Standard library only; no model or licensed asset imports.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BASELINE_SHA256 = "34566e9356c19f5a51e192470e80969a55095ff66beed80502581b7e95d2754a"
EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256 = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"
EXPECTED_RUNTIME_SOURCE_MANIFEST_SHA256 = "c887f1ee089f6a3976e44500f6444d7d6a9392f60bbe9d7f9c4b67bfe9abdd1d"
EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256 = "53fda25c2b6b97cf80bbb2827a7b0dfd13881d3a62c8c0412ea06b7793729241"
COMPACT_RUNTIME_PATHS = {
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
REQUIRED_MODULES = {
    "core", "camera", "furniture", "human", "perception", "reconstruction",
    "interaction", "refinement", "verification", "generation", "adapters",
    "pipeline", "cli",
}
FORBIDDEN_GENERIC_MODULES = {"utils", "common", "misc"}
FORBIDDEN_IMPORT_ROOTS = {"outputs", "training", "experiments", "research"}
SCORING_MODULE_NAMES = {"scoring", "score", "assess", "grading"}
MACHINE_PATH_RE = re.compile(r'[A-Za-z]:[\\/](?:Coding|Users)|worktrees[\\/]|/Users/[^/\s]+/|/home/[^/\s]+/')
OUTPUTS_PATH_RE = re.compile(r'[A-Za-z]:[\\/](?:Coding|Users)|worktrees|interaction-generation')
LINK_RE = re.compile(r'(!?)\[([^\]\n]+)\]\((?:<([^>\n]+)>|([^\s)]+))(?:[ \t]+["\'][^"\'\n]*["\'])?\)')
FENCE_RE = re.compile(r'```.*?```', re.S)
INLINE_CODE_RE = re.compile(r'`[^`\n]*`')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def git(root: Path, *args: str, check: bool = True) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=check, capture_output=True
    ).stdout


def visible_files(root: Path) -> set[str]:
    out = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z")
    return {part.decode("utf-8") for part in out.split(b"\0") if part}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# target graph and ownership
# ---------------------------------------------------------------------------

def find_cycles(edges: dict[str, list[str]]) -> list[list[str]]:
    state = {node: 0 for node in edges}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def visit(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in edges.get(node, []):
            if nxt not in state:
                state[nxt] = 0
            if state[nxt] == 0:
                visit(nxt)
            elif state[nxt] == 1:
                start = stack.index(nxt)
                cycles.append(stack[start:] + [nxt])
        stack.pop()
        state[node] = 2

    for node in list(edges):
        if state[node] == 0:
            visit(node)
    return cycles


def check_graph(edges: dict[str, list[str]], forbidden_edges: set[tuple[str, str]] | None = None) -> list[str]:
    failures: list[str] = []
    for node, targets in edges.items():
        if node not in edges:
            continue
        for t in targets:
            if t not in edges:
                failures.append(f"unknown dependency target {node}->{t}")
            if forbidden_edges and (node, t) in forbidden_edges:
                failures.append(f"forbidden dependency edge {node}->{t}")
    for cycle in find_cycles(edges):
        failures.append("dependency cycle: " + " -> ".join(cycle))
    return failures


def check_target_modules(config: dict, root: Path) -> list[str]:
    failures: list[str] = []
    modules = config.get("modules", {})
    names = set(modules)
    missing = REQUIRED_MODULES - names
    extra_generic = names & FORBIDDEN_GENERIC_MODULES
    if missing:
        failures.append("missing required target modules: " + ",".join(sorted(missing)))
    if extra_generic:
        failures.append("forbidden generic modules present: " + ",".join(sorted(extra_generic)))
    required_fields = (
        "target_path", "doc", "responsibilities", "non_responsibilities",
        "owned_data_definitions", "inputs", "outputs", "allowed_dependencies",
        "forbidden_dependencies", "current_source_modules", "migration_stage",
        "promotion_regression_requirements", "status",
    )
    for name, meta in modules.items():
        for field in required_fields:
            if not meta.get(field):
                failures.append(f"module {name}: missing ownership field {field}")
        doc = meta.get("doc")
        if doc and not (root / doc).exists():
            failures.append(f"module {name}: missing doc {doc}")
        target = meta.get("target_path")
        if target and not (root / target / "README.md").exists():
            failures.append(f"module {name}: missing target directory README at {target}README.md")
        allowed = set(meta.get("allowed_dependencies", []))
        forbidden_text = meta.get("forbidden_dependencies", "")
        forbidden_names = {n for n in names if n in forbidden_text.split("、")}
        both = allowed & forbidden_names
        if both:
            failures.append(f"module {name}: dependency both allowed and forbidden: {sorted(both)}")
    allowed_edges = {name: meta.get("allowed_edges", []) for name, meta in modules.items()}
    failures.extend(check_graph(allowed_edges))
    # explicit forbidden direction checks for target architecture
    forbidden_dirs = {("core", n) for n in names if n != "core"}
    forbidden_dirs |= {("perception", "reconstruction"), ("reconstruction", "training"),
                       ("verification", "generation"), ("verification", "refinement"),
                       ("pipeline", "training"), ("pipeline", "experiments")}
    for a, b in forbidden_dirs:
        if a in allowed_edges and b in allowed_edges.get(a, []):
            failures.append(f"target graph violates forbidden direction {a}->{b}")
    return failures


# ---------------------------------------------------------------------------
# formal source scans
# ---------------------------------------------------------------------------

def find_forbidden_references(text: str) -> list[dict]:
    findings: list[dict] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    root = mod.split(".")[0]
                    parts = mod.split(".")
                    if root in FORBIDDEN_IMPORT_ROOTS or mod.startswith("azimuth.training") or any(part in SCORING_MODULE_NAMES for part in parts):
                        findings.append({"kind": "forbidden_import", "module": mod})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0] if mod else ""
                parts = mod.split(".")
                if mod and (root in FORBIDDEN_IMPORT_ROOTS or mod.startswith("azimuth.training") or any(part in SCORING_MODULE_NAMES for part in parts)):
                    findings.append({"kind": "forbidden_import", "module": mod})
                for alias in node.names:
                    if alias.name in FORBIDDEN_IMPORT_ROOTS or alias.name in SCORING_MODULE_NAMES:
                        findings.append({"kind": "forbidden_import", "module": f"{mod}.{alias.name}".strip(".")})
    if re.search(r'outputs[/\\]training|outputs\.training', text):
        findings.append({"kind": "historical_outputs_reference", "module": "outputs/training"})
    if re.search(r'sys\.path\s*\.\s*(insert|append)', text):
        findings.append({"kind": "sys_path_mutation", "detail": "sys.path manipulation is forbidden in formal sources"})
    for m in MACHINE_PATH_RE.finditer(text):
        findings.append({"kind": "machine_absolute_path", "detail": m.group(0)})
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fname = None
                if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                    fname = "__import__"
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                    fname = "import_module"
                if fname:
                    arg = node.args[0] if node.args else None
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        mod = arg.value
                        root = mod.split(".")[0]
                        parts = mod.split(".")
                        if root in FORBIDDEN_IMPORT_ROOTS or mod.startswith("azimuth.training") or any(p in SCORING_MODULE_NAMES for p in parts):
                            findings.append({"kind": "forbidden_dynamic_import", "module": mod})
                    else:
                        findings.append({"kind": "unguarded_dynamic_import", "detail": fname})
    return findings


def scan_formal_sources(root: Path, config: dict) -> list[str]:
    failures: list[str] = []
    visible = visible_files(root)
    roots = config.get("formal_source_roots", ["src", "code/azimuth"])
    for rel in sorted(visible):
        if not rel.endswith(".py"):
            continue
        if not any(rel == r or rel.startswith(r.rstrip("/") + "/") for r in roots):
            continue
        if rel.startswith("code/azimuth/training/"):
            continue  # training package is a separate allowed module, not formal runtime
        try:
            text = (root / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            failures.append(f"unreadable formal source {rel}")
            continue
        for finding in find_forbidden_references(text):
            failures.append(f"formal source {rel}: {finding['kind']} {finding.get('module') or finding.get('detail')}")
    return failures


def _module_package_parts(rel: str) -> tuple[list[str] | None, str | None]:
    parts = Path(rel).parts
    if len(parts) < 3 or parts[0] != "src" or parts[1] != "azimuth":
        return None, None
    package_parts = ["azimuth"] + list(parts[2:-1])
    if parts[-1] == "__init__.py":
        module = ".".join(package_parts)
    else:
        module = ".".join(package_parts + [Path(parts[-1]).stem])
    return package_parts, module


def _resolve_import_targets(file_rel: str, node: ast.AST) -> list[str]:
    package_parts, _ = _module_package_parts(file_rel)
    if package_parts is None:
        return []
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
    elif isinstance(node, ast.ImportFrom):
        if node.level:
            base = package_parts
            for _ in range(node.level - 1):
                base = base[:-1] if base else []
            if not base:
                targets.append("." * node.level + (node.module or ""))
            else:
                mod = ".".join(base + ([node.module] if node.module else []))
                targets.append(mod)
                for alias in node.names:
                    if alias.name != "*":
                        targets.append(f"{mod}.{alias.name}")
        elif node.module:
            targets.append(node.module)
            for alias in node.names:
                if alias.name != "*":
                    targets.append(f"{node.module}.{alias.name}")
    return targets


def scan_formal_module_graph(root: Path, config: dict) -> tuple[list[str], dict]:
    """Strict isolation checks for future formal sources under src/azimuth/**.

    Checks resolved relative imports, absolute project imports, dynamic import
    calls and package initializer dependencies against the module ownership DAG.
    """
    failures: list[str] = []
    src_azimuth = root / "src" / "azimuth"
    modules_meta = config.get("modules", {})
    allowed = {name: set(meta.get("allowed_edges", [])) for name, meta in modules_meta.items()}
    package_init_dependencies: dict[str, list[str]] = {}
    package_init_files_scanned: list[str] = []
    if not src_azimuth.exists():
        return failures, {"package_init_dependencies": {}, "package_init_files": [], "formal_python_files": 0}
    for path in sorted(src_azimuth.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        package_parts, current_module = _module_package_parts(rel)
        if package_parts is None:
            continue
        if rel.endswith("__init__.py"):
            package_init_files_scanned.append(rel)
        current_component = package_parts[1] if len(package_parts) > 1 else None
        text = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            failures.append(f"formal module syntax error {rel}: {exc}")
            continue
        if current_component and current_component not in allowed:
            failures.append(f"formal module {rel}: top-level component {current_component} is not a registered target module")
        deps_for_file: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                targets = _resolve_import_targets(rel, node)
                for target in targets:
                    if target.startswith("."):
                        failures.append(f"formal module {rel}: relative import escapes package root: {target}")
                        continue
                    if target == "azimuth" or target.startswith("azimuth."):
                        parts = target.split(".")
                        target_component = parts[1] if len(parts) > 1 else None
                        if target_component:
                            if target_component in FORBIDDEN_GENERIC_MODULES:
                                failures.append(f"formal module {rel}: forbidden generic target {target_component}")
                            elif target_component not in allowed:
                                failures.append(f"formal module {rel}: unknown target module dependency {target_component}")
                            elif current_component and target_component != current_component and target_component not in allowed.get(current_component, set()):
                                failures.append(f"formal module {rel}: forbidden module dependency {current_component}->{target_component} ({target})")
                            # package initializer dependency identification
                            init_files = []
                            if (src_azimuth / "__init__.py").exists():
                                init_files.append("src/azimuth/__init__.py")
                            if target_component != "azimuth":
                                for i in range(2, len(parts)):
                                    init = src_azimuth.joinpath(*parts[1:i], "__init__.py")
                                    if init.exists():
                                        init_files.append(init.relative_to(root).as_posix())
                            if init_files:
                                deps_for_file.update(init_files)
                            if target_component == current_component:
                                continue
                    roots = target.split(".")
                    if roots and roots[0] in FORBIDDEN_IMPORT_ROOTS:
                        failures.append(f"formal module {rel}: forbidden historical/training import root {target}")
                    if any(p in SCORING_MODULE_NAMES for p in roots):
                        failures.append(f"formal module {rel}: forbidden scoring module import {target}")
            elif isinstance(node, ast.Call):
                dynamic_name = None
                if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                    dynamic_name = "__import__"
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                    dynamic_name = "importlib.import_module"
                if dynamic_name:
                    arg = node.args[0] if node.args else None
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        target = arg.value
                        if target.startswith("azimuth.") or target == "azimuth":
                            parts = target.split(".")
                            target_component = parts[1] if len(parts) > 1 else None
                            if target_component and current_component and target_component != current_component and target_component not in allowed.get(current_component, set()):
                                failures.append(f"formal module {rel}: forbidden dynamic module dependency {current_component}->{target_component} ({target})")
                        roots = target.split(".")
                        if roots and (roots[0] in FORBIDDEN_IMPORT_ROOTS or target.startswith("azimuth.training") or any(p in SCORING_MODULE_NAMES for p in roots)):
                            failures.append(f"formal module {rel}: forbidden dynamic import {target}")
                    else:
                        failures.append(f"formal module {rel}: unguarded non-literal {dynamic_name} call")
        if deps_for_file:
            package_init_dependencies[rel] = sorted(deps_for_file)
    return failures, {
        "package_init_dependencies": package_init_dependencies,
        "package_init_files": package_init_files_scanned,
        "formal_python_files": len(list(src_azimuth.rglob("*.py"))),
    }


def check_runtime_manifests(
    root: Path,
    expected_asset_sha: str | None = EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256,
    expected_source_sha: str | None = EXPECTED_RUNTIME_SOURCE_MANIFEST_SHA256,
) -> tuple[list[str], dict]:
    failures: list[str] = []
    configs = root / "configs/architecture"
    asset_path = configs / "expanded_runtime_assets.json"
    source_path = configs / "expanded_runtime_sources.json"
    report: dict = {}
    if not asset_path.exists():
        failures.append(f"missing runtime asset manifest: {asset_path.relative_to(root).as_posix()}")
        return failures, report
    asset_bytes = asset_path.read_bytes()
    actual_asset_sha = sha256_bytes(asset_bytes)
    report["asset_manifest_sha256"] = actual_asset_sha
    if expected_asset_sha and actual_asset_sha != expected_asset_sha:
        failures.append(f"runtime asset manifest sha256 changed: {actual_asset_sha} != {expected_asset_sha}")
    try:
        asset_manifest = json.loads(asset_bytes.decode("utf-8"))
    except Exception as exc:
        failures.append(f"invalid runtime asset manifest JSON: {exc}")
        return failures, report
    assets = asset_manifest.get("assets", [])
    if not isinstance(assets, list) or not assets:
        failures.append("runtime asset manifest has no registered assets")
        assets = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    tracked = set(git(root, "ls-files").decode("utf-8", errors="replace").splitlines())
    report["asset_count"] = len(assets)
    for entry in assets:
        lid = entry.get("logical_id", "")
        rel = entry.get("path", "")
        if not lid or lid in seen_ids:
            failures.append(f"runtime asset invalid/duplicate logical_id: {lid!r}")
        seen_ids.add(lid)
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            failures.append(f"runtime asset invalid path: {rel!r}")
            continue
        if rel in seen_paths:
            failures.append(f"runtime asset duplicate path: {rel}")
        seen_paths.add(rel)
        sha = entry.get("expected_sha256", "")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            failures.append(f"runtime asset {lid}: invalid expected_sha256")
        if "tracked_in_git_expected" not in entry or not isinstance(entry["tracked_in_git_expected"], bool):
            failures.append(f"runtime asset {lid}: missing tracked_in_git_expected boolean")
        else:
            is_tracked = rel in tracked
            if is_tracked != entry["tracked_in_git_expected"]:
                failures.append(f"runtime asset {lid}: tracked status {is_tracked} != expected {entry['tracked_in_git_expected']} ({rel})")
        if entry.get("tracked_in_git_expected") is True:
            p = root / rel
            if not p.exists():
                failures.append(f"tracked runtime asset file missing: {rel}")
            else:
                actual = sha256_bytes(p.read_bytes())
                if actual != sha:
                    failures.append(f"tracked runtime asset content hash mismatch: {rel} {actual} != {sha}")
    report["asset_tracked_count"] = sum(1 for e in assets if e.get("tracked_in_git_expected") is True)
    if not source_path.exists():
        failures.append(f"missing runtime source manifest: {source_path.relative_to(root).as_posix()}")
        return failures, report
    source_bytes = source_path.read_bytes()
    actual_source_sha = sha256_bytes(source_bytes)
    report["source_manifest_sha256"] = actual_source_sha
    if expected_source_sha and actual_source_sha != expected_source_sha:
        failures.append(f"runtime source manifest sha256 changed: {actual_source_sha} != {expected_source_sha}")
    try:
        source_manifest = json.loads(source_bytes.decode("utf-8"))
    except Exception as exc:
        failures.append(f"invalid runtime source manifest JSON: {exc}")
        return failures, report
    sources = source_manifest.get("sources", [])
    report["source_count"] = len(sources)
    if source_manifest.get("source_count") != len(sources):
        failures.append("runtime source manifest source_count does not match sources length")
    entry = source_manifest.get("entry", "")
    if not entry or entry not in {s.get("path") for s in sources}:
        failures.append(f"runtime source manifest entry missing from sources: {entry!r}")
    seen_sources: set[str] = set()
    for entry_s in sources:
        rel = entry_s.get("path", "")
        if not rel or rel in seen_sources:
            failures.append(f"runtime source duplicate/invalid path: {rel!r}")
            continue
        seen_sources.add(rel)
        if rel not in tracked:
            failures.append(f"runtime source is not tracked in git: {rel}")
            continue
        p = root / rel
        if not p.exists():
            failures.append(f"runtime source missing from worktree: {rel}")
            continue
        data = p.read_bytes()
        if (sha256_bytes(data) != entry_s.get("worktree_sha256") and sha256_bytes(canonical_lf(data)) != entry_s.get("lf_sha256")):
            failures.append(f"runtime source content changed vs manifest: {rel}")
        head_blob = git(root, "rev-parse", f"HEAD:{rel}").decode().strip()
        if head_blob != entry_s.get("git_blob"):
            failures.append(f"runtime source git blob changed vs manifest: {rel}")
    for required_init in ("code/azimuth/__init__.py", "code/azimuth/training/__init__.py"):
        report.setdefault("package_init_in_source_manifest", {})[required_init] = required_init in seen_sources
        if required_init not in seen_sources:
            failures.append(f"runtime source manifest missing package initializer: {required_init}")
    return failures, report


def check_r3c_runtime_assets(root: Path) -> tuple[list[str], dict]:
    """R3-C checks: compact 10-asset manifest identity/schema and safe replay tooling hygiene."""
    failures: list[str] = []
    report: dict = {}
    configs = root / "configs/architecture"
    compact_path = configs / "expanded_runtime_compact_v1.json"
    old_path = configs / "expanded_runtime_assets.json"
    if not compact_path.is_file():
        failures.append("missing compact runtime asset manifest definition: configs/architecture/expanded_runtime_compact_v1.json")
        return failures, report
    compact_bytes = compact_path.read_bytes()
    compact_sha = sha256_bytes(compact_bytes)
    report["compact_manifest_sha256"] = compact_sha
    if compact_sha != EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256:
        failures.append(f"compact runtime asset manifest sha256 changed: {compact_sha} != {EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256}")
    try:
        doc = json.loads(compact_bytes.decode("utf-8"))
    except Exception as exc:
        failures.append(f"invalid compact runtime asset manifest JSON: {exc}")
        return failures, report
    expected_top = {
        "schema_version": 1,
        "manifest_id": "azimuth.expanded.compact",
        "manifest_version": "R3-C-v1",
        "stage": "R3-C",
        "asset_count": 10,
    }
    for key, expected in expected_top.items():
        if doc.get(key) != expected:
            failures.append(f"compact manifest {key} mismatch: {doc.get(key)!r} != {expected!r}")
    assets = doc.get("assets")
    if not isinstance(assets, list) or len(assets) != 10:
        failures.append("compact manifest must declare exactly 10 assets")
        assets = []
    old_ids: set[str] = set()
    if old_path.is_file():
        try:
            old_ids = {e.get("logical_id") for e in json.loads(old_path.read_text(encoding="utf-8")).get("assets", [])}
        except Exception:
            old_ids = set()
    seen_ids, seen_paths = set(), set()
    for entry in assets:
        if not isinstance(entry, dict):
            failures.append("compact manifest entry must be an object")
            continue
        lid = entry.get("logical_id", "")
        rel = entry.get("path", "")
        sha = entry.get("expected_sha256", "")
        if lid not in COMPACT_RUNTIME_PATHS or lid in seen_ids or lid in old_ids:
            failures.append(f"compact manifest invalid/duplicate/mixed logical_id: {lid!r}")
            continue
        seen_ids.add(lid)
        if rel != COMPACT_RUNTIME_PATHS[lid]:
            failures.append(f"compact manifest path/layout mismatch for {lid}: {rel!r}")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or "\\" in rel:
            failures.append(f"compact manifest invalid relative path for {lid}: {rel!r}")
        if "outputs/training" in rel or rel.lower().startswith("outputs/"):
            failures.append(f"compact manifest must not contain historical outputs/training paths: {rel!r}")
        if rel in seen_paths:
            failures.append(f"compact manifest duplicate path: {rel}")
        seen_paths.add(rel)
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            failures.append(f"compact manifest invalid expected_sha256 for {lid}")
        if entry.get("role") != lid:
            failures.append(f"compact manifest role mismatch for {lid}")
        if entry.get("source_asset_logical_id") != COMPACT_SOURCE_IDS[lid]:
            failures.append(f"compact manifest provenance source id mismatch for {lid}")
        if entry.get("required") is not True:
            failures.append(f"compact manifest asset {lid} must be required")
    if seen_ids != set(COMPACT_RUNTIME_PATHS):
        failures.append(f"compact manifest incomplete logical ids: {sorted(set(COMPACT_RUNTIME_PATHS) - seen_ids)}")
    report["compact_asset_count"] = len(assets)
    # Runtime and tool constants must agree with the protected manifest definition.
    files_to_check = {
        "src/azimuth/adapters/assets.py": [EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256, EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256, "parse_runtime_manifest", "manifest identity changed", "ROLE_MAP"],
        "scripts/run_expanded_r3c.py": [EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256, EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256, "--asset-manifest", "--baseline-root", "R3C_REPLAY_REJECTED", "copy_only_no_hardlinks_no_deletion"],
        "scripts/prepare_expanded_compact_assets.py": [EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256, "copy_only_no_hardlinks_no_deletion", "manifest.json"],
        "scripts/r3c_safety.py": ["ReplaySafetyError", "validate_new_output_root"],
    }
    for rel, tokens in files_to_check.items():
        p = root / rel
        if not p.is_file():
            failures.append(f"missing R3-C tool/runtime file: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for tok in tokens:
            if tok not in text:
                failures.append(f"{rel}: missing required R3-C marker {tok!r}")
        if rel.startswith("scripts/") and any(bad in text for bad in ("rmtree", ".unlink(", "os.remove(", "shutil.move(", "os.link(", "os.symlink(")):
            failures.append(f"{rel}: contains forbidden deletion/link primitive for safe replay tools")
    report["safe_replay_scripts"] = [r for r in files_to_check if r.startswith("scripts/")]
    return failures, report


R3D_FROZEN_CASE_IDS = (
    "golden_paired_blind_01_combined_same_varied",
    "dev_paired_devel_01_base_plain",
    "dev_paired_devel_01_base_varied",
    "dev_paired_devel_01_combined_opposite_plain",
    "dev_paired_devel_01_combined_opposite_varied",
    "dev_paired_devel_01_left_plain",
    "dev_paired_devel_01_left_varied",
    "dev_paired_devel_04_combined_same_plain",
)


def check_r3d_outputs_registry(root: Path) -> tuple[list[str], dict]:
    """R3-D: 403-file registry integrity, migration ownership and portable case contract."""
    failures: list[str] = []
    report: dict = {}
    configs = root / "configs/architecture"
    rules_path = configs / "outputs_python_rules.json"
    registry_path = configs / "outputs_python_registry.json"
    portable_path = configs / "expanded_portable_cases.json"
    for p, label in ((rules_path, "rules"), (registry_path, "registry"), (portable_path, "portable cases")):
        if not p.is_file():
            failures.append(f"missing R3-D {label} config: {p.relative_to(root).as_posix()}")
    if failures:
        return failures, report
    try:
        rules = json.loads(rules_path.read_text(encoding="utf-8"))
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        portable = json.loads(portable_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid R3-D config JSON: {exc}"], report
    for name, doc in (("rules", rules), ("registry", registry), ("portable_cases", portable)):
        raw = json.dumps(doc, ensure_ascii=False)
        for m in MACHINE_PATH_RE.finditer(raw):
            failures.append(f"R3-D public config {name}: machine path {m.group(0)}")
    taxonomy = rules.get("taxonomy", {})
    statuses = rules.get("migration_statuses", {})
    allowed_targets = set(rules.get("allowed_target_directories", []))
    if rules.get("schema_version") != 1 or rules.get("stage") != "R3-D":
        failures.append("R3-D rules schema/stage mismatch")
    required_taxonomy = {"extracted_formal_runtime", "reproducible_experiment", "training_research_implementation",
                         "independent_scoring", "dev_or_diagnostic_tool", "unit_or_regression_test",
                         "historical_compatibility", "one_off_audit_or_archive", "pending_runtime_verification"}
    if set(taxonomy) != required_taxonomy:
        failures.append(f"R3-D rules taxonomy mismatch: {sorted(set(taxonomy) ^ required_taxonomy)}")
    entries = registry.get("entries", [])
    if registry.get("schema_version") != 1 or registry.get("stage") != "R3-D" or registry.get("total_files") != 403:
        failures.append("R3-D registry schema/stage/total_files mismatch")
    if not isinstance(entries, list) or len(entries) != 403:
        failures.append(f"R3-D registry must contain exactly 403 entries, got {len(entries) if isinstance(entries, list) else 'invalid'}")
        entries = entries if isinstance(entries, list) else []
    tracked_outputs = sorted(rel for rel in git(root, "ls-files", "outputs/**/*.py").decode("utf-8").splitlines()
                             if rel.startswith("outputs/") and rel.endswith(".py"))
    paths = [e.get("path") for e in entries]
    if len(paths) != len(set(paths)):
        failures.append("R3-D registry contains duplicate paths")
    if sorted(paths) != tracked_outputs:
        failures.append(f"R3-D registry path set mismatch: missing={len(set(tracked_outputs)-set(paths))} extra={len(set(paths)-set(tracked_outputs))}")
    for e in entries:
        p = e.get("path", "")
        if not isinstance(p, str) or not p.startswith("outputs/") or not p.endswith(".py") or Path(p).is_absolute() or ".." in Path(p).parts:
            failures.append(f"R3-D registry invalid path: {p!r}")
            continue
        if e.get("primary_category") not in taxonomy:
            failures.append(f"R3-D registry invalid category for {p}: {e.get('primary_category')!r}")
        if e.get("migration_status") not in statuses:
            failures.append(f"R3-D registry invalid migration status for {p}: {e.get('migration_status')!r}")
        td = e.get("target_directory", "")
        td_ok = any(td == base or td.startswith(base.rstrip("/") + "/") for base in allowed_targets)
        if not td_ok or not (root / td).is_dir():
            failures.append(f"R3-D registry target directory missing/not allowed for {p}: {td!r}")
        fp = root / p
        if not fp.is_file():
            failures.append(f"R3-D registry path missing in worktree: {p}")
            continue
        data = fp.read_bytes()
        if e.get("canonical_sha256") != sha256_bytes(canonical_lf(data)) or e.get("bytes_sha256") != sha256_bytes(data):
            failures.append(f"R3-D registry content hash mismatch for {p}")
        if e.get("git_blob") != git(root, "rev-parse", f"HEAD:{p}").decode().strip():
            failures.append(f"R3-D registry git blob mismatch for {p}")
        if e.get("migration_status") in ("symbols_migrated_r3d", "test_semantics_migrated_r3d"):
            for t in e.get("new_tests", []):
                tf = t.split("::")[0]
                if not (root / tf).is_file():
                    failures.append(f"R3-D migrated test target missing for {p}: {tf}")
                for meth in t.split("::")[1:]:
                    if meth and (root / tf).is_file() and f"def {meth}(" not in (root / tf).read_text(encoding="utf-8") and f"class {meth}(" not in (root / tf).read_text(encoding="utf-8"):
                        failures.append(f"R3-D migrated test method/class missing for {p}: {meth}")
            nm = e.get("new_module", "")
            if nm:
                candidates = [nm] if ";" not in nm else [x.strip().removeprefix("split: ") for x in nm.split(";")]
                for cand in candidates:
                    if cand.endswith(".py"):
                        path_ok = (root / cand).is_file()
                    else:
                        path_ok = (root / (cand.replace(".", "/") + ".py")).is_file()
                    if not path_ok:
                        failures.append(f"R3-D migrated module target missing for {p}: {cand}")
    # required targeted corrections and test/not-test distinctions
    by_path = {e.get("path"): e for e in entries}
    checks = {
        "outputs/training/arm_local_image_study/render_test.py": lambda e: (e.get("primary_category") != "unit_or_regression_test" and e.get("has_unittest_testcase") is False and "import_time_side_effect" in e.get("roles", [])),
        "outputs/training/foot_gradient_study/check_gradient.py": lambda e: (e.get("primary_category") == "unit_or_regression_test" and e.get("has_unittest_testcase") is True and e.get("migration_status") == "test_semantics_migrated_r3d"),
        "outputs/training/support_margin_study/check_margin.py": lambda e: (e.get("primary_category") == "unit_or_regression_test" and e.get("has_unittest_testcase") is True and e.get("migration_status") == "test_semantics_migrated_r3d"),
        "outputs/training/support_vertical_study/vertical_loss.py": lambda e: (e.get("primary_category") == "training_research_implementation" and e.get("migration_status") == "symbols_migrated_r3d" and "support_height_loss" in e.get("new_symbols", [])),
    }
    for p, pred in checks.items():
        e = by_path.get(p)
        if not e:
            failures.append(f"R3-D registry missing required correction entry: {p}")
        elif not pred(e):
            failures.append(f"R3-D registry required correction mismatch for {p}")
    # rules/migrated experiment ownership and tests
    migrated_exps = rules.get("migrated_experiments", [])
    if len(migrated_exps) != 3:
        failures.append(f"R3-D rules migrated_experiments must contain 3 entries, got {len(migrated_exps)}")
    total_symbols = 0
    total_tests = 0
    target_test_file = root / rules.get("target_test_file", "")
    test_text = target_test_file.read_text(encoding="utf-8") if target_test_file.is_file() else ""
    if not target_test_file.is_file():
        failures.append("R3-D migrated regression test file missing")
    for exp in migrated_exps:
        src = exp.get("source_file", "")
        target = exp.get("target_module", "")
        syms = exp.get("symbols", [])
        total_symbols += len(syms)
        total_tests += len(exp.get("migrated_test_methods", []))
        if src not in by_path:
            failures.append(f"R3-D migrated source not registered: {src}")
        tp = root / target
        if not tp.is_file():
            failures.append(f"R3-D migrated target module missing: {target}")
        else:
            ttree = ast.parse(tp.read_text(encoding="utf-8"))
            defined = {n.name for n in ttree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            for s in syms:
                if s not in defined:
                    failures.append(f"R3-D migrated symbol missing in target {target}: {s}")
        for tf in exp.get("tests", []):
            if tf not in by_path:
                failures.append(f"R3-D migrated test source not registered: {tf}")
        for m in exp.get("migrated_test_methods", []):
            if f"def {m}(" not in test_text:
                failures.append(f"R3-D migrated test semantics missing in target test file: {m}")
    if total_symbols != 5 or total_tests != 7:
        failures.append(f"R3-D migrated symbol/test count mismatch: symbols={total_symbols} tests={total_tests}")
    # experiments/legacy_repro must stay pure and independent
    exp_root = root / "experiments/legacy_repro"
    exp_files = sorted(exp_root.rglob("*.py")) if exp_root.is_dir() else []
    if not exp_files:
        failures.append("R3-D experiments/legacy_repro package missing")
    for p in exp_files:
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        if MACHINE_PATH_RE.search(text):
            failures.append(f"R3-D legacy_repro machine path in {rel}")
        for tok in ("outputs/", "outputs.", "research/", "research.", "code/azimuth", "training/", "experiments.legacy_repro", "sys.path"):
            if tok in text and tok != "experiments.legacy_repro":
                failures.append(f"R3-D legacy_repro forbidden historical/dynamic token {tok!r} in {rel}")
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            failures.append(f"R3-D legacy_repro syntax error {rel}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] not in {"torch", "experiments"}:
                        failures.append(f"R3-D legacy_repro forbidden import {a.name} in {rel}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module and node.module.split(".")[0] not in {"torch", "experiments"}:
                    failures.append(f"R3-D legacy_repro forbidden import {node.module} in {rel}")
            elif isinstance(node, ast.Call):
                fname = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if fname in {"open", "exec", "__import__", "load_state_dict", "load"}:
                    failures.append(f"R3-D legacy_repro forbidden call {fname} in {rel}")
    # portable fixed-case manifest contract
    if portable.get("schema_version") != 1 or portable.get("stage") != "R3-D":
        failures.append("R3-D portable manifest schema/stage mismatch")
    if portable.get("expected_case_count") != 8 or tuple(portable.get("expected_case_ids", ())) != R3D_FROZEN_CASE_IDS:
        failures.append("R3-D portable manifest expected case count/ids mismatch")
    pcases = portable.get("cases", [])
    if not isinstance(pcases, list) or len(pcases) != 8 or [c.get("logical_id") for c in pcases] != list(R3D_FROZEN_CASE_IDS):
        failures.append("R3-D portable manifest cases do not preserve frozen eight logical ids/order")
        pcases = []
    if portable.get("reference_or_answer_inputs_allowed") is not False:
        failures.append("R3-D portable manifest must explicitly disallow reference/answer inputs")
    lineages = set()
    for c in pcases:
        lid = c.get("logical_id", "")
        if c.get("relative_directory") != f"cases/{lid}" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", lid):
            failures.append(f"R3-D portable manifest invalid logical/relative path: {lid!r}")
        if len(c.get("images", [])) != 3 or len({i.get("camera_id") for i in c.get("images", [])}) != 3:
            failures.append(f"R3-D portable manifest must have 3 unique images for {lid}")
        for img in c.get("images", []):
            irel = img.get("image", "")
            if not irel or Path(irel).is_absolute() or ".." in Path(irel).parts or "\\" in irel:
                failures.append(f"R3-D portable manifest unsafe image path for {lid}: {irel!r}")
            if any(tok in irel.lower() for tok in ("reference", "label", "pose.npz", "mesh.npz", "golden", "scoring")):
                failures.append(f"R3-D portable manifest forbidden image token for {lid}: {irel!r}")
        lineages.add(c.get("action_lineage"))
    if len(lineages) != 5:
        failures.append(f"R3-D portable manifest action lineages mismatch: {sorted(lineages)}")
    if "outputs/training" in portable_path.read_text(encoding="utf-8"):
        failures.append("R3-D portable manifest contains historical outputs/training path")
    report = {
        "registry_total": len(entries), "categories": sorted({e.get("primary_category") for e in entries}),
        "migrated_experiments": len(migrated_exps), "migrated_symbols": total_symbols,
        "migrated_test_methods": total_tests, "portable_cases": len(pcases),
        "portable_case_ids": list(R3D_FROZEN_CASE_IDS),
    }
    return failures, report


def check_r3d_replay_safety(root: Path) -> tuple[list[str], dict]:
    """R3-D: generic safety layer, no stage prefix whitelist, write protection and wrapper entry."""
    failures: list[str] = []
    report: dict = {}
    scripts = root / "scripts"
    required = ["replay_safety.py", "expanded_portable_cases.py", "run_expanded_r3c.py",
                "compare_expanded_r3c.py", "prepare_expanded_compact_assets.py", "r3c_safety.py",
                "classify_outputs_python_r3d.py", "verify_migrated_legacy_symbols.py"]
    for name in required:
        if not (scripts / name).is_file():
            failures.append(f"R3-D required tool missing: scripts/{name}")
    safe_names = ["replay_safety.py", "expanded_portable_cases.py", "run_expanded_r3c.py",
                  "compare_expanded_r3c.py", "prepare_expanded_compact_assets.py", "r3c_safety.py"]
    for name in safe_names:
        p = scripts / name
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for bad in ("rmtree", ".unlink(", "os.remove(", "shutil.move(", "os.link(", "os.symlink("):
            if bad in text:
                failures.append(f"scripts/{name}: forbidden deletion/link primitive {bad!r}")
        if "architecture-r3" in text or "architecture-r2" in text or "architecture-r1" in text:
            failures.append(f"scripts/{name}: hardcoded stage audit prefix whitelist/reference remains")
        if MACHINE_PATH_RE.search(text):
            failures.append(f"scripts/{name}: machine-specific absolute path")
    replay = (scripts / "replay_safety.py").read_text(encoding="utf-8") if (scripts / "replay_safety.py").is_file() else ""
    for token in ("ReplaySafetyError", "is_active_audit_dir", "resolve_active_audit_root", "validate_new_output_root",
                  "validate_root_separation", "refuse_historical_audit_target"):
        if token not in replay:
            failures.append(f"scripts/replay_safety.py missing generic safety primitive {token!r}")
    r3c_safety = (scripts / "r3c_safety.py").read_text(encoding="utf-8") if (scripts / "r3c_safety.py").is_file() else ""
    if "from replay_safety import" not in r3c_safety:
        failures.append("scripts/r3c_safety.py must delegate to replay_safety")
    run_text = (scripts / "run_expanded_r3c.py").read_text(encoding="utf-8") if (scripts / "run_expanded_r3c.py").is_file() else ""
    for token in ("--entry", "legacy", "--audit-root", "sealed_outputs_receipt.json",
                  "outputs_sealed_before_baseline_read", "normalize_fixed_cases_for_replay",
                  "validate_root_separation"):
        if token not in run_text:
            failures.append(f"scripts/run_expanded_r3c.py missing R3-D safety feature marker {token!r}")
    if "baseline_cases = " in run_text.split("sealed_outputs_receipt.json")[0]:
        failures.append("scripts/run_expanded_r3c.py loads baseline before sealing outputs")
    cmp_text = (scripts / "compare_expanded_r3c.py").read_text(encoding="utf-8") if (scripts / "compare_expanded_r3c.py").is_file() else ""
    for token in ("validate_new_output_root", "FROZEN_CASE_IDS", "expanded_portable_cases.json"):
        if token not in cmp_text:
            failures.append(f"scripts/compare_expanded_r3c.py missing R3-D write/set protection marker {token!r}")
    if 'default=ROOT / "outputs/local_audit/' in cmp_text:
        failures.append("scripts/compare_expanded_r3c.py still defaults to a historical audit directory")
    if "open(output_dir / \"intermediate_equivalence.csv\", \"w\"" in cmp_text:
        failures.append("scripts/compare_expanded_r3c.py still overwrites comparison CSV in write mode")
    prep_text = (scripts / "prepare_expanded_compact_assets.py").read_text(encoding="utf-8") if (scripts / "prepare_expanded_compact_assets.py").is_file() else ""
    if "from replay_safety import" not in prep_text:
        failures.append("scripts/prepare_expanded_compact_assets.py must use generic replay_safety")
    trace_text = (scripts / "trace_expanded_src.py").read_text(encoding="utf-8") if (scripts / "trace_expanded_src.py").is_file() else ""
    if "--entry-script" not in trace_text:
        failures.append("scripts/trace_expanded_src.py missing legacy wrapper actual-execution support")
    report["safe_tools"] = safe_names
    return failures, report


def check_r4a_core_camera(root: Path) -> tuple[list[str], dict]:
    """R4-A: public coordinate/camera interfaces, dependency purity, wiring and tool metadata."""
    failures: list[str] = []
    report: dict = {}
    required = [
        "src/azimuth/core/coordinates.py", "src/azimuth/core/rotations.py", "src/azimuth/core/transforms.py",
        "src/azimuth/core/math.py", "src/azimuth/camera/model.py", "src/azimuth/camera/calibration.py",
        "src/azimuth/camera/projection.py", "src/azimuth/camera/rays.py", "src/azimuth/camera/crop.py",
        "src/azimuth/camera/io.py",
    ]
    for rel in required:
        if not (root / rel).is_file():
            failures.append(f"R4-A required core/camera module missing: {rel}")
    if failures:
        return failures, report
    allowed_by_component = {
        "core": {"core"},
        "camera": {"core", "camera"},
    }
    for component, allowed in allowed_by_component.items():
        for path in sorted((root / "src/azimuth" / component).glob("*.py")):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            if MACHINE_PATH_RE.search(text):
                failures.append(f"R4-A {rel}: machine path")
            if re.search(r"sys\.path\s*\.\s*(insert|append)", text):
                failures.append(f"R4-A {rel}: sys.path mutation")
            try:
                tree = ast.parse(text)
            except SyntaxError as exc:
                failures.append(f"R4-A {rel}: syntax error {exc}")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "bpy" or alias.name.startswith("bpy."):
                            failures.append(f"R4-A {rel}: forbidden bpy import")
                        if alias.name == "azimuth" or alias.name.startswith("azimuth."):
                            parts = alias.name.split(".")
                            target = parts[1] if len(parts) > 1 else None
                            if target and target not in allowed:
                                failures.append(f"R4-A {rel}: forbidden azimuth dependency {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "bpy" or mod.startswith("bpy."):
                        failures.append(f"R4-A {rel}: forbidden bpy import")
                    if node.level == 0 and mod and (mod == "azimuth" or mod.startswith("azimuth.")):
                        parts = mod.split(".")
                        target = parts[1] if len(parts) > 1 else None
                        if target and target not in allowed:
                            failures.append(f"R4-A {rel}: forbidden azimuth dependency {mod}")
    wiring = {
        "src/azimuth/human/body.py": ["azimuth.core.coordinates", "azimuth.core.rotations"],
        "src/azimuth/camera/io.py": ["azimuth.camera.calibration", "load_camera_records", "normalized_camera_feature", "crop_camera_feature", "validate_calibration_record"],
        "src/azimuth/camera/projection.py": ["azimuth.camera.model", "project_normalized_torch"],
        "src/azimuth/camera/calibration.py": ["azimuth.camera.model", "azimuth.core.coordinates", "azimuth.core.transforms", "crop_intrinsics"],
        "src/azimuth/camera/model.py": ["azimuth.core.coordinates"],
        "src/azimuth/camera/rays.py": ["azimuth.camera.model"],
        "src/azimuth/camera/crop.py": ["EXPANDED_LOWER_CROP_POLICY", "EXPANDED_LOWER_WORK_VOLUME_M", "crop_intrinsics", "pixel_bounds_from_projected"],
        "src/azimuth/perception/images.py": ["crop_for_camera", "calibrated_crop"],
        "src/azimuth/pipeline/expanded_inference.py": ["load_case_cameras", "camera_vector"],
        "src/azimuth/refinement/observations.py": ["project_joints"],
    }
    for rel, tokens in wiring.items():
        p = root / rel
        if not p.is_file():
            failures.append(f"R4-A wiring file missing: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for tok in tokens:
            if tok not in text:
                failures.append(f"R4-A wiring marker missing in {rel}: {tok}")
    reports = {}
    for rel, tokens in {
        "scripts/compare_expanded_r3c.py": ["execution_group", "comparison_profile", "run_id", "_trace_context", "stage", "case_id"],
        "scripts/trace_expanded_src.py": ["execution_group", "comparison_profile", "trace_tool_contract_version", "stage"],
        "scripts/expanded_portable_cases.py": ["_validate_portable_input_cases", "load_and_validate_manifest", "normalize_fixed_cases_for_replay"],
    }.items():
        p = root / rel
        if not p.is_file():
            failures.append(f"R4-A tool missing: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for tok in tokens:
            if tok not in text:
                failures.append(f"R4-A tool marker missing in {rel}: {tok}")
        if MACHINE_PATH_RE.search(text):
            failures.append(f"R4-A tool machine path in {rel}")
        if any(bad in text for bad in ("rmtree", ".unlink(", "os.remove(", "shutil.move(", "os.link(", "os.symlink(")):
            failures.append(f"R4-A tool forbidden deletion/link primitive in {rel}")
        reports[rel] = "checked"
    portable_text_path = root / "scripts/expanded_portable_cases.py"
    if not portable_text_path.is_file():
        failures.append("R4-A portable validator script missing")
    else:
        portable_text = portable_text_path.read_text(encoding="utf-8", errors="replace")
        if portable_text.count("_validate_portable_input_cases(") < 3:
            failures.append("R4-A portable validator does not share input validation across validate CLI and replay")
    report = {"required_modules": len(required), "wiring_files": len(wiring), "tools_checked": len(reports)}
    return failures, report


def check_r4b_human(root: Path) -> tuple[list[str], dict]:
    """R4-B: public human module purity, wiring, template/pose contract and Blender isolation."""
    failures = []
    required = [
        "src/azimuth/human/model.py", "src/azimuth/human/skeleton.py", "src/azimuth/human/pose.py",
        "src/azimuth/human/serialization.py", "src/azimuth/human/kinematics.py", "src/azimuth/human/skinning.py",
        "src/azimuth/human/body.py", "src/azimuth/human/regions.py", "src/azimuth/human/landmarks.py",
        "src/azimuth/adapters/blender_human.py", "scripts/blender_human_worker.py",
    ]
    for rel in required:
        if not (root / rel).is_file():
            failures.append(f"R4-B required human/Blender module missing: {rel}")
    if failures:
        return failures, {}
    for path in sorted((root / "src/azimuth/human").glob("*.py")):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        if MACHINE_PATH_RE.search(text):
            failures.append(f"R4-B {rel}: machine path")
        if re.search(r"sys\.path\s*\.\s*(insert|append)", text):
            failures.append(f"R4-B {rel}: sys.path mutation")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "bpy" or alias.name.startswith("bpy."):
                        failures.append(f"R4-B {rel}: forbidden bpy import")
                    if alias.name == "azimuth" or alias.name.startswith("azimuth."):
                        parts = alias.name.split(".")
                        target = parts[1] if len(parts) > 1 else None
                        if target not in (None, "core", "human"):
                            failures.append(f"R4-B {rel}: forbidden azimuth dependency {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "bpy" or mod.startswith("bpy."):
                    failures.append(f"R4-B {rel}: forbidden bpy import")
                if node.level == 0 and mod and (mod == "azimuth" or mod.startswith("azimuth.")):
                    parts = mod.split(".")
                    target = parts[1] if len(parts) > 1 else None
                    if target not in (None, "core", "human"):
                        failures.append(f"R4-B {rel}: forbidden azimuth dependency {mod}")
    for rel, tokens in {
        "src/azimuth/human/body.py": ["load_template", "forward_skeleton", "skin_vertices", "forward_batch", "expected_sha256", "template_identity"],
        "src/azimuth/human/serialization.py": ["flat_hand_mean=True", "use_pca=False", "allow_pickle=False", "fixed_pose"],
        "src/azimuth/reconstruction/pose_codec.py": ["azimuth.human.pose", "unpack_pose"],
        "src/azimuth/pipeline/expanded_inference.py": ["assets.digest", "expected_sha256"],
        "src/azimuth/adapters/blender_human.py": ["subprocess", "verify_posed_body", "export_posed_body", "binding_matches"],
        "scripts/blender_human_worker.py": ["bpy", "build_pose", "verify_pose"],
        "docs/contracts/smplx.md": ["flat_hand_mean=True", "transl", "packed[69]", "fixed_pose", "R4-B"],
    }.items():
        p = root / rel
        if not p.is_file():
            failures.append(f"R4-B wiring/doc file missing: {rel}")
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for tok in tokens:
            if tok not in text:
                failures.append(f"R4-B wiring/doc marker missing in {rel}: {tok}")
    adapter_tree = ast.parse((root / "src/azimuth/adapters/blender_human.py").read_text(encoding="utf-8", errors="replace"))
    for node in ast.walk(adapter_tree):
        if isinstance(node, ast.Import) and any(a.name == "bpy" or a.name.startswith("bpy.") for a in node.names):
            failures.append("R4-B adapters.blender_human must not import bpy")
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "bpy":
            failures.append("R4-B adapters.blender_human must not import bpy")
    return failures, {"required_modules": len(required), "human_purity": "checked"}


def check_r3b_runtime_boundary(root: Path, python_executable: str | None = None) -> tuple[list[str], dict]:
    """R3-B checks: packaged runtime manifest, legacy wrapper, real import origins."""
    failures: list[str] = []
    report: dict = {}
    packaged = root / "src/azimuth/runtime_assets.json"
    config = root / "configs/architecture/expanded_runtime_assets.json"
    if not packaged.is_file():
        failures.append(f"missing packaged runtime asset manifest: {packaged.relative_to(root).as_posix()}")
    else:
        data = packaged.read_bytes()
        digest = sha256_bytes(data)
        report["packaged_manifest_sha256"] = digest
        if digest != EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256:
            failures.append(f"packaged runtime asset manifest sha256 changed: {digest}")
        if not config.is_file() or data != config.read_bytes():
            failures.append("packaged runtime asset manifest differs from configs/architecture/expanded_runtime_assets.json")
    legacy = root / "legacy/expanded/predict.py"
    if not legacy.is_file():
        failures.append("missing legacy/expanded/predict.py compatibility wrapper")
    else:
        text = legacy.read_text(encoding="utf-8")
        report["legacy_wrapper_sha256"] = sha256_bytes(legacy.read_bytes())
        if "from azimuth.cli.expanded import main" not in text:
            failures.append("legacy wrapper does not call azimuth.cli.expanded")
        if "Old azimuth package shadowing" not in text:
            failures.append("legacy wrapper lacks package-origin shadowing check")
        if not re.search(r"sys\.path\.insert\(\s*0\s*,\s*str\(SRC_ROOT\)\s*\)", text):
            failures.append("legacy wrapper does not bootstrap only SRC_ROOT")
        sys_path_lines = [line.strip() for line in text.splitlines() if "sys.path" in line]
        if any("SRC_ROOT" not in line for line in sys_path_lines):
            failures.append("legacy wrapper has unexpected extra sys.path mutation")
        if any(tok in text for tok in ("outputs/training", "azimuth.training", "research/", "experiments/", "importlib", "runpy", "exec(", "subprocess")):
            failures.append("legacy wrapper references forbidden historical dynamic/import mechanisms")
        for m in MACHINE_PATH_RE.finditer(text):
            failures.append(f"legacy wrapper machine-specific absolute path: {m.group(0)}")
    probe_failures, probe_report = probe_r3b_import_origins(root, python_executable)
    failures.extend(probe_failures)
    report["import_origin_probe"] = probe_report
    return failures, report


def probe_r3b_import_origins(root: Path, python_executable: str | None = None) -> tuple[list[str], dict]:
    import tempfile
    python_executable = python_executable or sys.executable
    script = """
import importlib, json, pkgutil, sys
from pathlib import Path
import azimuth
expected = Path(sys.argv[1]).resolve()
origin = Path(azimuth.__file__).resolve()
modules = {"azimuth": str(origin)}
for _, name, _ in pkgutil.walk_packages(azimuth.__path__, azimuth.__name__ + "."):
    mod = importlib.import_module(name)
    f = getattr(mod, "__file__", None)
    if f:
        modules[name] = str(Path(f).resolve())
print(json.dumps({"origin": str(origin), "modules": modules}, ensure_ascii=True))
"""
    env = os.environ.copy()
    for key in ("PYTHONPATH", "AZIMUTH_ASSET_ROOT"):
        env.pop(key, None)
    env["PYTHONPATH"] = str((root / "src").resolve())
    env["PYTHONUTF8"] = "1"
    with tempfile.TemporaryDirectory(prefix="az_guard_probe_") as td:
        proc = subprocess.run(
            [python_executable, "-B", "-X", "utf8", "-c", script, str((root / "src").resolve())],
            cwd=td, env=env, capture_output=True, text=True, timeout=120,
        )
    failures: list[str] = []
    report: dict = {"returncode": proc.returncode, "stdout_tail": proc.stdout[-300:], "stderr_tail": proc.stderr[-300:]}
    if proc.returncode != 0:
        failures.append(f"real import origin probe failed rc={proc.returncode}: {proc.stderr.strip()[-300:]}")
        return failures, report
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        failures.append(f"real import origin probe invalid JSON: {exc}")
        return failures, report
    expected_pkg = (root / "src/azimuth").resolve()
    origin = Path(data["origin"]).resolve()
    report["azimuth_origin"] = str(origin)
    report["module_count"] = len(data.get("modules", {}))
    if origin != (expected_pkg / "__init__.py"):
        failures.append(f"azimuth.__file__ is not src/azimuth/__init__.py: {origin}")
    bad = []
    for name, filename in sorted(data.get("modules", {}).items()):
        p = Path(filename).resolve()
        if not p.is_relative_to(expected_pkg):
            bad.append({"module": name, "file": str(p)})
    report["modules_outside_src_azimuth"] = bad
    if bad:
        failures.append(f"real import origin probe loaded modules outside src/azimuth: {bad[:3]}")
    return failures, report


# ---------------------------------------------------------------------------
# legacy baseline and protected files
# ---------------------------------------------------------------------------

def check_baseline_integrity(baseline_path: Path, expected_sha: str) -> list[str]:
    if not baseline_path.exists():
        return [f"missing legacy baseline {baseline_path}"]
    actual = sha256_bytes(baseline_path.read_bytes())
    if actual != expected_sha:
        return [f"legacy baseline sha256 changed: {actual} != {expected_sha}"]
    return []


def check_outputs_python_baseline(root: Path, baseline: dict) -> list[str]:
    failures: list[str] = []
    entries = baseline.get("historical_outputs_python", {}).get("entries", [])
    expected = {row["path"]: row for row in entries}
    current = {
        rel for rel in visible_files(root)
        if rel.startswith("outputs/") and rel.endswith(".py")
    }
    missing = sorted(set(expected) - current)
    added = sorted(current - set(expected))
    for p in missing:
        failures.append(f"registered historical outputs Python missing or replaced: {p}")
    for p in added:
        failures.append(f"new tracked/visible Python under outputs is forbidden: {p}")
    for rel in sorted(set(expected) & current):
        data = (root / rel).read_bytes()
        actual = sha256_bytes(canonical_lf(data))
        if actual != expected[rel]["sha256"]:
            failures.append(f"protected historical outputs Python content changed: {rel}")
    return failures


def check_protected_files(root: Path, baseline: dict) -> list[str]:
    failures: list[str] = []
    protected = baseline.get("baseline_file_protection", {}).get("protected_files", {})
    for rel, meta in sorted(protected.items()):
        path = root / rel
        if not path.exists():
            failures.append(f"protected file missing: {rel}")
            continue
        data = path.read_bytes()
        expected = meta.get("sha256")
        candidates = {sha256_bytes(data), sha256_bytes(canonical_lf(data))}
        if expected and expected not in candidates:
            failures.append(f"protected file content changed: {rel}")
    return failures


def check_hardcoded_outputs_debt(root: Path, baseline: dict) -> list[str]:
    failures: list[str] = []
    registered = {row["path"] for row in baseline.get("legacy_hardcoded_path_files", [])}
    current = set()
    for rel in visible_files(root):
        if rel.startswith("outputs/") and rel.endswith(".py"):
            try:
                text = (root / rel).read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if OUTPUTS_PATH_RE.search(text):
                current.add(rel)
    for p in sorted(current - registered):
        failures.append(f"unregistered hardcoded absolute/cross-worktree path in historical outputs source: {p}")
    for p in sorted(registered - current):
        failures.append(f"registered hardcoded-path debt file changed or no longer matches (baseline integrity requires authorized update): {p}")
    return failures


# ---------------------------------------------------------------------------
# documentation links, anchors and machine paths
# ---------------------------------------------------------------------------

def slugify(heading: str) -> str:
    text = heading.strip().lower()
    text = re.sub(r'`([^`]*)`', r'\1', text)
    text = re.sub(r'[^\w\u4e00-\u9fff\- ]', '', text)
    text = text.replace(' ', '-')
    text = re.sub(r'-+', '-', text).strip('-')
    return text


def heading_slugs(path: Path) -> set[str]:
    slugs = set()
    counts: dict[str, int] = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    fenced = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if fenced:
            continue
        m = re.match(r'^#{1,6}\s+(.*?)\s*#*\s*$', line)
        if m:
            base = slugify(m.group(1))
            n = counts.get(base, 0)
            counts[base] = n + 1
            slugs.add(base if n == 0 else f"{base}-{n}")
    return slugs


def is_guarded_document(rel: str) -> bool:
    if not rel.endswith(".md"):
        return False
    if rel in {"README.md", "SPEC.md", "architecture.md", "AGENTS.md"}:
        return True
    if rel.startswith("docs/") or rel.startswith("src/"):
        return True
    if rel.endswith("README.md") and not rel.startswith(("outputs/", "research/")):
        return True
    if rel in {"research/unified_v1/README.md", "research/geometry_refiner/README.md"}:
        return True
    return False


def check_doc_links(root: Path, visible: set[str] | None = None) -> list[str]:
    failures: list[str] = []
    visible = visible if visible is not None else visible_files(root)
    md_files = sorted(rel for rel in visible if is_guarded_document(rel))
    for rel in md_files:
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        testable = FENCE_RE.sub("", text)
        testable = INLINE_CODE_RE.sub("", testable)
        for m in LINK_RE.finditer(testable):
            bang, label, angle_target, plain_target = m.groups()
            target = angle_target or plain_target
            if not target:
                continue
            if re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target):
                continue
            if target.startswith("//"):
                continue
            target_path, _, fragment = target.partition("#")
            if target_path.startswith("/"):
                failures.append(f"{rel}: absolute local link not allowed: {target}")
                continue
            if target_path:
                from urllib.parse import unquote
                resolved = (path.parent / unquote(target_path)).resolve()
                try:
                    rel_target = resolved.relative_to(root.resolve()).as_posix()
                except ValueError:
                    failures.append(f"{rel}: link escapes repository: {target}")
                    continue
                if resolved.is_file():
                    if rel_target not in visible:
                        failures.append(f"{rel}: missing local link target {target_path}")
                        continue
                elif not resolved.is_dir():
                    failures.append(f"{rel}: missing local link target {target_path}")
                    continue
                target_file = resolved
            else:
                target_file = path
            if fragment:
                from urllib.parse import unquote
                frag = unquote(fragment).strip().lower()
                slugs = {s.lower() for s in heading_slugs(target_file)}
                if frag not in slugs:
                    failures.append(f"{rel}: missing anchor #{fragment} in {target_file.relative_to(root).as_posix()}")
    return failures


def check_docs_machine_paths(root: Path) -> list[str]:
    failures: list[str] = []
    for rel in sorted(visible_files(root)):
        if not is_guarded_document(rel):
            continue
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        for m in MACHINE_PATH_RE.finditer(text):
            failures.append(f"{rel}: machine-specific absolute/cross-worktree path {m.group(0)}")
    return failures


# ---------------------------------------------------------------------------
# Asset-3 long-term asset governance guard (lightweight incremental registry checks;
# full content hash audit stays in adapters.assets.AssetResolver.audit_integrity)
# ---------------------------------------------------------------------------

RUNTIME_ASSET_ROLES = {
    "neutral_template", "chair", "upper_encoder", "lower_encoder", "expanded_weights",
    "expanded_outcome", "expanded_decision", "expanded_training", "geometry_decision",
    "geometry_training",
}
RUNTIME_ASSET_VISIBILITY = {"local_project", "local_licensed", "public_project"}
RUNTIME_ASSET_LICENSE = {"project_internal", "local_licensed_smplx", "third_party_local", "project_public"}
RUNTIME_ASSET_LIFECYCLE = {"frozen_required", "active_project_working", "compatibility_required"}
RUNTIME_BUNDLES = {"character.smplx_neutral", "furniture.legacy_hard_chair"}
ALLOWED_ASSET_VISIBILITY = {
    "local_project", "local_licensed", "public_project", "restricted_license",
    "training_supervision", "scoring_sealed", "sealed_audit", "historical_audit",
}
ALLOWED_ASSET_LICENSE = {
    "project_internal", "local_licensed_smplx", "third_party_local",
    "project_public", "restricted_license", "license_pending",
}
ALLOWED_ASSET_LIFECYCLE = {
    "frozen_required", "active_project_working", "compatibility_required",
    "historical_training_output", "historical_audit_evidence",
    "frozen_or_fixed_package", "historical_archive_or_output", "regenerable_cache",
    "sealed_evidence",
}
ASSET_RELPATH_RE = re.compile(r"^(?!/)(?!.*(?:^|/)\.\.(?:/|$))(?!.*\\)(?!.*:).+$")


def _asset_project_root(root: Path) -> Path:
    for candidate in (root, *root.parents):
        if (candidate / ".git").is_dir() and all((candidate / m).is_file() for m in ("AGENTS.md", "SPEC.md", "architecture.md")):
            return candidate
    return root


def check_asset_governance(root: Path) -> tuple[list[str], dict]:
    """Check unified registry invariants without scanning the whole 295k project tree or hashing large assets."""
    failures: list[str] = []
    report: dict = {}
    registry = root / "configs/assets/project_assets_v1.json"
    if not registry.is_file():
        return [], {"skipped": "no project asset registry in this root"}
    try:
        doc = json.loads(registry.read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"invalid project asset registry JSON: {exc}"], {}
    if not isinstance(doc, dict):
        return ["project asset registry must be an object"], {}
    for bad in ("project_root", "asset_root", "root"):
        if bad in doc:
            failures.append(f"project asset registry must not declare trusted root {bad!r}")
    if doc.get("schema_version") != 3:
        failures.append(f"project asset registry schema_version must be 3, got {doc.get('schema_version')!r}")
    if doc.get("registry_version") != "Asset-3-v1":
        failures.append(f"project asset registry version must be Asset-3-v1, got {doc.get('registry_version')!r}")
    project_root = _asset_project_root(root)
    assets = doc.get("assets", [])
    bundles = doc.get("bundles", [])
    if not isinstance(assets, list) or not isinstance(bundles, list):
        return failures + ["registry assets and bundles must be lists"], {}
    legacy_default_paths = {}
    legacy_manifest_path = root / "configs/architecture/expanded_runtime_assets.json"
    if legacy_manifest_path.is_file():
        try:
            legacy_doc = json.loads(legacy_manifest_path.read_text(encoding="utf-8"))
            legacy_default_paths = {e["logical_id"]: e["path"] for e in legacy_doc.get("assets", []) if isinstance(e, dict) and "logical_id" in e and "path" in e}
        except Exception as exc:
            failures.append(f"invalid legacy-13 runtime manifest during asset governance check: {exc}")
    asset_versions: dict[str, list[dict]] = {}
    asset_roles: dict[str, dict] = {}
    asset_aliases: set[str] = set()
    all_ids = set()
    for entry in assets:
        if not isinstance(entry, dict):
            failures.append("asset entry must be an object")
            continue
        lid = entry.get("logical_id"); ver = entry.get("version")
        if not isinstance(lid, str) or not isinstance(ver, str) or not lid or not ver:
            failures.append(f"asset entry invalid logical_id/version: {lid!r}@{ver!r}")
            continue
        key = (lid, ver)
        seen = {(a.get("logical_id"), a.get("version")) for a in asset_versions.get(lid, [])}
        if key in seen:
            failures.append(f"duplicate asset logical_id/version: {lid}@{ver}")
        asset_versions.setdefault(lid, []).append(entry)
        all_ids.add(lid)
        rel = entry.get("relative_path")
        if not isinstance(rel, str) or not ASSET_RELPATH_RE.match(rel) or ".." in rel.split("/"):
            failures.append(f"asset {lid} invalid relative_path: {rel!r}")
            continue
        bad_legacy = [p for p in entry.get("legacy_relative_paths", []) if not isinstance(p, str) or not ASSET_RELPATH_RE.match(p)]
        if bad_legacy:
            failures.append(f"asset {lid} invalid legacy_relative_paths: {bad_legacy}")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            failures.append(f"asset {lid} invalid sha256")
        size = entry.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            failures.append(f"asset {lid} invalid bytes")
        if entry.get("visibility") not in ALLOWED_ASSET_VISIBILITY:
            failures.append(f"asset {lid} invalid visibility {entry.get('visibility')!r}")
        if entry.get("license") not in ALLOWED_ASSET_LICENSE:
            failures.append(f"asset {lid} invalid license {entry.get('license')!r}")
        if entry.get("lifecycle_status") not in ALLOWED_ASSET_LIFECYCLE:
            failures.append(f"asset {lid} invalid lifecycle_status {entry.get('lifecycle_status')!r}")
        resolved = (project_root / rel).resolve(strict=False)
        if not resolved.is_relative_to(project_root.resolve()):
            failures.append(f"asset {lid} path escapes project root: {rel}")
        if not resolved.is_file():
            failures.append(f"asset {lid} canonical file missing: {rel}")
        for alias in entry.get("aliases", []):
            if alias in all_ids or alias in asset_aliases:
                failures.append(f"duplicate/conflicting asset alias: {alias!r}")
            asset_aliases.add(alias)
        for role in entry.get("consumer_roles", []):
            if role in asset_roles:
                failures.append(f"duplicate asset consumer_role: {role!r}")
            asset_roles[role] = entry
            if role in RUNTIME_ASSET_ROLES:
                if entry.get("visibility") not in RUNTIME_ASSET_VISIBILITY:
                    failures.append(f"runtime role {role} has forbidden visibility {entry.get('visibility')!r}")
                if entry.get("license") not in RUNTIME_ASSET_LICENSE:
                    failures.append(f"runtime role {role} has forbidden license {entry.get('license')!r}")
                if entry.get("lifecycle_status") not in RUNTIME_ASSET_LIFECYCLE:
                    failures.append(f"runtime role {role} has forbidden lifecycle {entry.get('lifecycle_status')!r}")
        compat = set(entry.get("compatibility", []))
        if rel.startswith("outputs/"):
            allowed_compat = "historical_default_entry_path_required" in compat and legacy_default_paths.get(lid) == rel
            # Two existing research files stay in place. No runtime roles or path wildcards.
            research_pins = {
                "control_weights": ("weights.pt", "28f693e2032a150fa4115ac9b80c259249ff0b18b4b1eccc210a57f1afab67e1"),
                "control_training": ("training.json", "d5ad37496c752fb53badcff84bbcda9d23ac0ce65fd357df9a866ba73ed7aec6"),
            }
            allowed_research = (
                lid in research_pins and ver == "v1"
                and (rel, sha) == ("outputs/training/combined_motion_study/results/control/" +
                                   research_pins[lid][0], research_pins[lid][1])
                and entry.get("asset_kind") == "research_artifact"
                and entry.get("lifecycle_status") == "historical_training_output"
                and entry.get("consumer_roles") == ["research_" + lid]
                and compat == {"research_candidate_only"})
            if not (allowed_compat or allowed_research):
                if any(r in RUNTIME_ASSET_ROLES for r in entry.get("consumer_roles", [])):
                    failures.append(f"runtime role still depends on historical outputs path without protected default-entry exception: {lid} -> {rel}")
                else:
                    failures.append(f"asset canonical path under outputs/ lacks protected default-entry exception: {lid} -> {rel}")
        elif "historical_default_entry_path_required" in compat:
            failures.append(f"asset {lid} declares historical_default_entry_path_required with non-historical path {rel!r}")
    for required_role in sorted(RUNTIME_ASSET_ROLES):
        if required_role not in asset_roles:
            failures.append(f"missing runtime asset consumer role: {required_role}@{asset_roles.get(required_role, {}).get('version', '')}")
    bundle_versions: dict[str, list[dict]] = {}
    bundle_roles: dict[str, dict] = {}
    bundle_aliases: set[str] = set()
    allowed_canonical_paths = set()
    for a in assets:
        if isinstance(a, dict) and isinstance(a.get("relative_path"), str):
            allowed_canonical_paths.add(a["relative_path"])
    for bundle in bundles:
        if not isinstance(bundle, dict):
            failures.append("bundle entry must be an object")
            continue
        lid = bundle.get("logical_id"); ver = bundle.get("version")
        if not isinstance(lid, str) or not isinstance(ver, str) or not lid or not ver:
            failures.append(f"bundle invalid logical_id/version: {lid!r}@{ver!r}")
            continue
        if lid in asset_versions:
            failures.append(f"bundle logical_id conflicts with asset logical_id: {lid}")
        key = (lid, ver)
        seen = {(b.get("logical_id"), b.get("version")) for b in bundle_versions.get(lid, [])}
        if key in seen:
            failures.append(f"duplicate bundle logical_id/version: {lid}@{ver}")
        bundle_versions.setdefault(lid, []).append(bundle)
        all_ids.add(lid)
        if bundle.get("visibility") not in ALLOWED_ASSET_VISIBILITY:
            failures.append(f"bundle {lid} invalid visibility {bundle.get('visibility')!r}")
        if bundle.get("license") not in ALLOWED_ASSET_LICENSE:
            failures.append(f"bundle {lid} invalid license {bundle.get('license')!r}")
        if bundle.get("lifecycle_status") not in ALLOWED_ASSET_LIFECYCLE:
            failures.append(f"bundle {lid} invalid lifecycle_status {bundle.get('lifecycle_status')!r}")
        for alias in bundle.get("aliases", []):
            if alias in all_ids or alias in asset_aliases or alias in bundle_aliases:
                failures.append(f"duplicate/conflicting bundle alias: {alias!r}")
            bundle_aliases.add(alias)
        for role in bundle.get("consumer_roles", []):
            if role in asset_roles or role in bundle_roles:
                failures.append(f"duplicate bundle consumer_role: {role!r}")
            bundle_roles[role] = bundle
        members = bundle.get("members")
        if not isinstance(members, list) or (not members and not (bundle.get("bundle_kind") == "sealed_bundle" and bundle.get("visibility") == "sealed_audit")):
            failures.append(f"bundle {lid} missing required members")
            members = members if isinstance(members, list) else []
        member_roles = set()
        for member in members:
            if not isinstance(member, dict):
                failures.append(f"bundle {lid} member must be an object")
                continue
            mrole = member.get("role")
            if mrole in member_roles:
                failures.append(f"bundle {lid} duplicate member role {mrole!r}")
            member_roles.add(mrole)
            aid = member.get("asset_id")
            if aid is not None:
                if aid not in asset_versions:
                    failures.append(f"bundle {lid} references missing asset_id {aid!r}")
                    continue
                aver = member.get("asset_version")
                if aver is None:
                    if len(asset_versions[aid]) != 1:
                        failures.append(f"bundle {lid} ambiguous asset_version for multi-version asset {aid!r}")
                else:
                    match = [a for a in asset_versions[aid] if a.get("version") == aver]
                    if not match:
                        failures.append(f"bundle {lid} missing asset version {aid}@{aver}")
            else:
                mrel = member.get("relative_path")
                if not isinstance(mrel, str) or not ASSET_RELPATH_RE.match(mrel) or ".." in mrel.split("/"):
                    failures.append(f"bundle {lid} member invalid relative_path {mrel!r}")
                else:
                    allowed_canonical_paths.add(mrel)
                    if not (project_root / mrel).is_file():
                        failures.append(f"bundle {lid} inline member file missing: {mrel}")
                if not isinstance(member.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", member.get("sha256", "")):
                    failures.append(f"bundle {lid} member invalid sha256")
                if not isinstance(member.get("bytes"), int) or isinstance(member.get("bytes"), bool) or member.get("bytes") < 0:
                    failures.append(f"bundle {lid} member invalid bytes")
            if isinstance(member.get("relative_path"), str) and member.get("asset_id") is not None:
                if not ASSET_RELPATH_RE.match(member["relative_path"]) or ".." in member["relative_path"].split("/"):
                    failures.append(f"bundle {lid} asset alias path invalid: {member['relative_path']!r}")
                allowed_canonical_paths.add(member["relative_path"])
        for dep in bundle.get("depends_on", []):
            if dep == lid or (dep not in bundle_versions and dep not in asset_versions):
                failures.append(f"bundle {lid} has missing/self dependency {dep!r}")
        if lid in RUNTIME_BUNDLES:
            if bundle.get("visibility") not in RUNTIME_ASSET_VISIBILITY or bundle.get("license") not in RUNTIME_ASSET_LICENSE or bundle.get("lifecycle_status") not in RUNTIME_ASSET_LIFECYCLE:
                failures.append(f"runtime bundle {lid} violates runtime access policy")
            if lid not in bundle_roles:
                failures.append(f"runtime bundle {lid} missing vocabulary/role binding")
            for member in members if isinstance(members, list) else []:
                if isinstance(member, dict) and member.get("asset_id") in asset_versions:
                    for a in asset_versions[member["asset_id"]]:
                        if a.get("visibility") not in RUNTIME_ASSET_VISIBILITY or a.get("license") not in RUNTIME_ASSET_LICENSE or a.get("lifecycle_status") not in RUNTIME_ASSET_LIFECYCLE:
                            failures.append(f"runtime bundle {lid} member {member.get('asset_id')} violates runtime access policy")
    for role, entry in asset_roles.items():
        if not entry.get("version"):
            failures.append(f"consumer role {role} lacks explicit version")
    for role, bundle in bundle_roles.items():
        if not bundle.get("version"):
            failures.append(f"bundle consumer role {role} lacks explicit version")
    # Canonical asset library: every physical file under assets/ must be registered or a declared alias provenance exception.
    assets_root = project_root / "assets"
    physical_assets = []
    if assets_root.is_dir():
        for base, dirs, names in os.walk(assets_root):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__"}]
            for n in names:
                p = Path(base) / n
                rel = p.relative_to(project_root).as_posix()
                physical_assets.append(rel)
                if rel not in allowed_canonical_paths and rel != "assets/README.md":
                    failures.append(f"unregistered file under unified assets root: {rel}")
        file_names = [p.name.lower() for p in assets_root.rglob("*") if p.is_file()]
        if len(file_names) != len(set(file_names)) and any(k in " ".join(file_names) for k in ("smplx", "onnx", "weights")):
            pass
    # Frozen package locations restricted to registered small/frozen assets.
    for rel_dir, allowed_suffix in (("research/unified_v1/assets", ".onnx"), ("model/characters/smplx_neutral", "")):
        d = project_root / rel_dir
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    rel = p.relative_to(project_root).as_posix()
                    if rel not in allowed_canonical_paths:
                        failures.append(f"unregistered file under protected asset package location: {rel}")
    # Formal runtime source must not directly depend on historical outputs model paths or machine/cross-worktree paths.
    src_root = root / "src/azimuth"
    if src_root.is_dir():
        for p in src_root.rglob("*.py"):
            rel = p.relative_to(root).as_posix()
            text = p.read_text(encoding="utf-8", errors="replace")
            if "outputs/training" in text or "outputs\\\\training" in text:
                failures.append(f"formal source directly references historical outputs/training model path: {rel}")
            for m in MACHINE_PATH_RE.finditer(text):
                failures.append(f"formal source has machine/cross-worktree path: {rel}: {m.group(0)}")
    # Resolver must not require a second physical file for asset alias members.
    assets_py = root / "src/azimuth/adapters/assets.py"
    if assets_py.is_file():
        text = assets_py.read_text(encoding="utf-8", errors="replace")
        if "member.relative_path is not None and member.relative_path != asset_ref.relative_path" in text:
            failures.append("AssetResolver still requires physical alias path for bundle asset_id members")
        if "asset_ref.relative_path\n" not in text and "asset_ref.relative_path" not in text:
            failures.append("AssetResolver missing canonical asset alias resolution semantics")
    # Run lock must keep declared vs verified vs consumed separate (schema 2/3 evidence).
    lock_py = root / "src/azimuth/pipeline/run_lock.py"
    pipe_py = root / "src/azimuth/pipeline/expanded_inference.py"
    if lock_py.is_file():
        ltext = lock_py.read_text(encoding="utf-8", errors="replace")
        for key in ("declared_assets", "verified_assets", "consumed_assets", "consumed_bundles"):
            if key not in ltext:
                failures.append(f"run_lock missing required lock field {key}")
    if pipe_py.is_file():
        ptext = pipe_py.read_text(encoding="utf-8", errors="replace")
        for key in ("assets.validate_bundle_roles(", "assets.validate_roles(", "declared_assets=assets.asset_states()", "verified_assets=assets.verified_assets()", "consumed_assets=assets.access_records()"):
            if key not in ptext:
                failures.append(f"expanded inference missing required asset lock/validation call: {key}")
    report.update({
        "asset_count": len(assets), "bundle_count": len(bundles),
        "registered_asset_physical_files": len(physical_assets),
        "runtime_roles": sorted(RUNTIME_ASSET_ROLES),
        "runtime_bundles": sorted(RUNTIME_BUNDLES),
        "historical_default_entry_layout_exceptions": sorted(
            a.get("logical_id") for a in assets
            if isinstance(a, dict) and "historical_default_entry_path_required" in a.get("compatibility", [])),
        "incremental_only": True,
        "full_content_audit": "separate explicit AssetResolver.audit_integrity(authorized=True)",
    })
    return failures, report


# ---------------------------------------------------------------------------
# aggregate run
# ---------------------------------------------------------------------------

def check_training_boundary(root: Path) -> list[str]:
    """Offline optimization may use public math but not scoring or historical executables."""
    failures = []
    for path in (root / "training").rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [entry.name for entry in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
                modules.extend(f"{node.module}.{item.name}" for item in node.names)
            for name in modules:
                if (name.split(".")[0] in {"outputs", "experiments", "research", "runpy", "importlib"}
                        or name.startswith(("azimuth.training", "azimuth.verification"))):
                    failures.append(f"{rel}:{node.lineno} forbidden training dependency {name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if any(term in node.value for term in ("held_out.json", "outcome.json", "decision.json",
                                                       "development.json", "selected_fast")):
                    failures.append(f"{rel}:{node.lineno} training reads evaluation or release field")
    return failures


def run_checks(root: Path = ROOT, expected_baseline_sha: str = EXPECTED_BASELINE_SHA256) -> dict:
    configs = root / "configs/architecture"
    baseline_path = configs / "legacy_baseline.json"
    modules_path = configs / "modules.json"
    result = {
        "stage": "R4-B",
        "root_relative": ".",
        "target_graph": {"status": "PASS", "failures": [], "checks": {}},
        "legacy_scan": {"status": "PASS", "failures": [], "checks": {}},
        "runtime_diagnostic": {"status": "PASS", "failures": [], "checks": {}},
        "overall": "PASS",
    }
    if not modules_path.exists():
        result["target_graph"]["failures"].append(f"missing {modules_path}")
        modules = {}
    else:
        modules = load_json(modules_path)
        failures = check_target_modules(modules, root)
        result["target_graph"]["failures"].extend(failures)
    result["target_graph"]["failures"].extend(check_training_boundary(root))
    formal_failures = scan_formal_sources(root, modules) if modules else []
    result["target_graph"]["checks"]["formal_source_forbidden_reference_failures"] = formal_failures
    if formal_failures:
        result["target_graph"]["failures"].extend(formal_failures)
    if modules:
        strict_failures, strict_report = scan_formal_module_graph(root, modules)
        result["target_graph"]["checks"]["strict_formal_module_failures"] = strict_failures
        result["target_graph"]["checks"]["strict_formal_module_report"] = strict_report
        if strict_failures:
            result["target_graph"]["failures"].extend(strict_failures)

    baseline = None
    if not baseline_path.exists():
        result["legacy_scan"]["failures"].append(f"missing {baseline_path}")
    else:
        integrity_failures = check_baseline_integrity(baseline_path, expected_baseline_sha)
        result["legacy_scan"]["checks"]["baseline_integrity_failures"] = integrity_failures
        result["legacy_scan"]["failures"].extend(integrity_failures)
        if not integrity_failures:
            baseline = load_json(baseline_path)
            protected_failures = check_protected_files(root, baseline)
            result["legacy_scan"]["checks"]["protected_file_failures"] = protected_failures
            result["legacy_scan"]["failures"].extend(protected_failures)
            outputs_failures = check_outputs_python_baseline(root, baseline)
            result["legacy_scan"]["checks"]["outputs_python_baseline_failures"] = outputs_failures
            result["legacy_scan"]["failures"].extend(outputs_failures)
            debt_failures = check_hardcoded_outputs_debt(root, baseline)
            result["legacy_scan"]["checks"]["hardcoded_outputs_debt_failures"] = debt_failures
            result["legacy_scan"]["failures"].extend(debt_failures)
            result["legacy_scan"]["checks"]["registered_outputs_python_count"] = len(baseline.get("historical_outputs_python", {}).get("entries", []))
            result["legacy_scan"]["checks"]["registered_hardcoded_debt_count"] = len(baseline.get("legacy_hardcoded_path_files", []))
            result["legacy_scan"]["checks"]["legacy_dependency_debt_count"] = len(baseline.get("legacy_dependency_debt", []))
    doc_failures = check_doc_links(root)
    machine_failures = check_docs_machine_paths(root)
    result["legacy_scan"]["checks"]["doc_link_failures"] = doc_failures
    result["legacy_scan"]["checks"]["doc_machine_path_failures"] = machine_failures
    result["legacy_scan"]["failures"].extend(doc_failures)
    result["legacy_scan"]["failures"].extend(machine_failures)
    runtime_failures, runtime_report = check_runtime_manifests(root)
    result["runtime_diagnostic"]["checks"]["runtime_manifest_failures"] = runtime_failures
    result["runtime_diagnostic"]["checks"]["runtime_manifest_report"] = runtime_report
    result["runtime_diagnostic"]["failures"].extend(runtime_failures)
    boundary_failures, boundary_report = check_r3b_runtime_boundary(root)
    result["runtime_diagnostic"]["checks"]["r3b_runtime_boundary_failures"] = boundary_failures
    result["runtime_diagnostic"]["checks"]["r3b_runtime_boundary_report"] = boundary_report
    result["runtime_diagnostic"]["failures"].extend(boundary_failures)
    r3c_failures, r3c_report = check_r3c_runtime_assets(root)
    result["runtime_diagnostic"]["checks"]["r3c_runtime_assets_failures"] = r3c_failures
    result["runtime_diagnostic"]["checks"]["r3c_runtime_assets_report"] = r3c_report
    result["runtime_diagnostic"]["failures"].extend(r3c_failures)
    r3d_registry_failures, r3d_registry_report = check_r3d_outputs_registry(root)
    result["legacy_scan"]["checks"]["r3d_outputs_registry_failures"] = r3d_registry_failures
    result["legacy_scan"]["checks"]["r3d_outputs_registry_report"] = r3d_registry_report
    result["legacy_scan"]["failures"].extend(r3d_registry_failures)
    r3d_safety_failures, r3d_safety_report = check_r3d_replay_safety(root)
    result["runtime_diagnostic"]["checks"]["r3d_replay_safety_failures"] = r3d_safety_failures
    result["runtime_diagnostic"]["checks"]["r3d_replay_safety_report"] = r3d_safety_report
    result["runtime_diagnostic"]["failures"].extend(r3d_safety_failures)
    r4a_failures, r4a_report = check_r4a_core_camera(root)
    result["runtime_diagnostic"]["checks"]["r4a_core_camera_failures"] = r4a_failures
    result["runtime_diagnostic"]["checks"]["r4a_core_camera_report"] = r4a_report
    result["runtime_diagnostic"]["failures"].extend(r4a_failures)
    r4b_failures, r4b_report = check_r4b_human(root)
    result["runtime_diagnostic"]["checks"]["r4b_human_failures"] = r4b_failures
    result["runtime_diagnostic"]["checks"]["r4b_human_report"] = r4b_report
    result["runtime_diagnostic"]["failures"].extend(r4b_failures)
    asset_failures, asset_report = check_asset_governance(root)
    result["runtime_diagnostic"]["checks"]["asset_governance_failures"] = asset_failures
    result["runtime_diagnostic"]["checks"]["asset_governance_report"] = asset_report
    result["runtime_diagnostic"]["failures"].extend(asset_failures)

    result["target_graph"]["checks"]["required_modules"] = sorted(REQUIRED_MODULES)
    result["target_graph"]["checks"]["module_count"] = len(modules.get("modules", {})) if modules else 0
    result["target_graph"]["checks"]["graph_cycles"] = find_cycles({k: v.get("allowed_edges", []) for k, v in modules.get("modules", {}).items()}) if modules else []
    result["target_graph"]["status"] = "PASS" if not result["target_graph"]["failures"] else "FAIL"
    result["legacy_scan"]["status"] = "PASS" if not result["legacy_scan"]["failures"] else "FAIL"
    result["runtime_diagnostic"]["status"] = "PASS" if not result["runtime_diagnostic"]["failures"] else "FAIL"
    result["overall"] = "PASS" if all(result[k]["status"] == "PASS" for k in ("target_graph", "legacy_scan", "runtime_diagnostic")) else "FAIL"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", type=Path, default=None, help="Write full result JSON to this path")
    parser.add_argument("--expected-baseline-sha", default=EXPECTED_BASELINE_SHA256)
    args = parser.parse_args(argv)
    result = run_checks(args.root.resolve(), args.expected_baseline_sha)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "overall": result["overall"],
        "target_graph": result["target_graph"]["status"],
        "legacy_scan": result["legacy_scan"]["status"],
        "runtime_diagnostic": result["runtime_diagnostic"]["status"],
        "failures": result["target_graph"]["failures"] + result["legacy_scan"]["failures"] + result["runtime_diagnostic"]["failures"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if result["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
