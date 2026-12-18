"""Safe maintained replay entry for the standalone expanded runtime.

Generic stage-neutral safety: active unsealed audit handling, fresh exclusive
run root, sealed historical audit protection, portable fixed-case validation,
copy-only isolated environments, optional tracing, and post-sealing strict final
comparison. Supports the new CLI entry and actual execution of the legacy
compatibility wrapper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_safety import (  # noqa: E402
    ReplaySafetyError, sha_file, validate_new_output_root, refuse_historical_audit_target,
    default_protected_roots, is_link_like, validate_root_separation, resolve_active_audit_root,
)
from expanded_portable_cases import normalize_fixed_cases_for_replay  # noqa: E402

LEGACY_MANIFEST_SHA = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"
COMPACT_MANIFEST_SHA = "53fda25c2b6b97cf80bbb2827a7b0dfd13881d3a62c8c0412ea06b7793729241"
LEGACY_IDS = frozenset({
    "smplx_neutral_template", "chair_cad", "upper_landmark_weights",
    "pose_mesh_contact_stage4", "upper_encoder", "lower_encoder",
    "expanded_selection_outcome", "expanded_decision", "expanded_weights",
    "expanded_training_manifest", "geometry_decision", "geometry_weights",
    "geometry_training_manifest",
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


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_manifest_document(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise ReplaySafetyError(f"runtime asset manifest missing: {manifest_path}")
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ReplaySafetyError(f"invalid runtime asset manifest JSON: {exc}") from exc
    entries = doc.get("assets")
    if not isinstance(entries, list):
        raise ReplaySafetyError("runtime asset manifest has no assets list")
    if digest == LEGACY_MANIFEST_SHA:
        variant = "legacy-13"
        allowed_ids = LEGACY_IDS
        expected_count = 13
    elif digest == COMPACT_MANIFEST_SHA:
        variant = "compact-10"
        allowed_ids = frozenset(COMPACT_PATHS)
        expected_count = 10
        if (doc.get("schema_version"), doc.get("manifest_id"), doc.get("manifest_version"), doc.get("stage"), doc.get("asset_count")) != (1, "azimuth.expanded.compact", "R3-C-v1", "R3-C", 10):
            raise ReplaySafetyError("compact runtime manifest schema/id/version mismatch")
    else:
        raise ReplaySafetyError(f"unrecognized runtime asset manifest identity (changed or mixed): {digest}")
    if len(entries) != expected_count:
        raise ReplaySafetyError(f"runtime asset manifest must declare exactly {expected_count} assets")
    seen_ids, seen_paths = set(), set()
    for entry in entries:
        lid = entry.get("logical_id")
        rel = entry.get("path")
        expected = entry.get("expected_sha256")
        if lid not in allowed_ids or lid in seen_ids:
            raise ReplaySafetyError(f"invalid/duplicate/mixed logical_id for {variant}: {lid!r}")
        seen_ids.add(lid)
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or "\\" in rel:
            raise ReplaySafetyError(f"invalid relative asset path for {lid}: {rel!r}")
        if rel in seen_paths:
            raise ReplaySafetyError(f"duplicate asset path in manifest: {rel}")
        seen_paths.add(rel)
        if variant == "compact-10":
            if COMPACT_PATHS[lid] != rel:
                raise ReplaySafetyError(f"compact manifest mixed path/layout for {lid}: {rel!r} != {COMPACT_PATHS[lid]!r}")
            if entry.get("role") != lid:
                raise ReplaySafetyError(f"compact manifest role mismatch for {lid}")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ReplaySafetyError(f"invalid expected_sha256 for {lid}")
    if seen_ids != set(allowed_ids):
        raise ReplaySafetyError(f"runtime asset manifest logical ids incomplete: {sorted(set(allowed_ids) - seen_ids)}")
    if variant == "compact-10" and any(lid in LEGACY_IDS for lid in seen_ids):
        raise ReplaySafetyError("compact manifest mixes legacy logical ids")
    return {"variant": variant, "manifest_sha256": digest, "manifest_path": manifest_path, "entries": entries, "document": doc}


def _copy_new_file(src, dest, expected_sha, label):
    src, dest = Path(src), Path(dest)
    if dest.exists() or is_link_like(dest):
        raise ReplaySafetyError(f"refusing to overwrite existing {label}: {dest}")
    if not src.is_file():
        raise ReplaySafetyError(f"missing {label} source: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fin, open(dest, "xb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    actual = sha_file(dest)
    if actual != expected_sha:
        raise ReplaySafetyError(f"post-copy sha256 mismatch for {label} {dest}: {actual} != {expected_sha}")
    return {"source": str(src), "destination": str(dest), "sha256": expected_sha, "bytes": dest.stat().st_size}


def _validate_asset_root_entries(asset_root, entries, variant):
    asset_root = Path(asset_root).resolve()
    if not asset_root.is_dir():
        raise ReplaySafetyError(f"asset root is not a directory: {asset_root}")
    records = []
    for entry in entries:
        rel = entry["path"]
        src = (asset_root / rel).resolve()
        if not src.is_relative_to(asset_root):
            raise ReplaySafetyError(f"asset path escapes asset root: {rel}")
        if not src.is_file():
            raise ReplaySafetyError(f"missing registered asset: {entry['logical_id']} at {rel}")
        actual = sha_file(src)
        if actual != entry["expected_sha256"]:
            raise ReplaySafetyError(f"asset sha256 mismatch for {entry['logical_id']} at {rel}: {actual} != {entry['expected_sha256']}")
        records.append({"logical_id": entry["logical_id"], "path": rel, "source": str(src), "sha256": actual, "bytes": src.stat().st_size})
    return records


def _validate_fixed_cases(fixed_cases_path, input_root):
    return normalize_fixed_cases_for_replay(fixed_cases_path, input_root)


def _load_baseline_case(baseline_root, logical_id):
    d = Path(baseline_root) / logical_id
    if not d.is_dir():
        raise ReplaySafetyError(f"baseline directory missing for {logical_id}: {d}")
    run_meta = d / "run.json"
    if run_meta.is_file():
        meta = json.loads(run_meta.read_text(encoding="utf-8"))
        exit_code = meta.get("exit_code")
        stdout_text = meta.get("stdout_text")
        if stdout_text is None and (d / "stdout.txt").is_file():
            stdout_text = (d / "stdout.txt").read_text(encoding="utf-8")
    else:
        exit_code = None
        stdout_text = (d / "stdout.txt").read_text(encoding="utf-8") if (d / "stdout.txt").is_file() else None
    if exit_code is None or stdout_text is None:
        raise ReplaySafetyError(f"baseline run metadata missing exit_code/stdout for {logical_id}")
    for name in ("pose.npz", "mesh.npz", "checks.json"):
        if not (d / name).is_file():
            raise ReplaySafetyError(f"baseline missing {name} for {logical_id}")
    return {"output_dir": d, "stdout_text": stdout_text, "exit_code": int(exit_code)}


def _clean_subprocess_env(env_root, include_pythonpath=True):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "AZIMUTH_ASSET_ROOT", "AZIMUTH_MODEL_DIR", "AZIMUTH_EXPANDED_GEOMETRY"):
        env.pop(key, None)
    if include_pythonpath:
        env["PYTHONPATH"] = str(env_root / "src")
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_safe_replay(args):
    source_root = Path(args.source_root).resolve()
    runtime_source_root = Path(args.runtime_source_root).resolve() if args.runtime_source_root else source_root
    asset_root = Path(args.asset_root).resolve()
    fixed_cases_path = Path(args.fixed_cases).resolve()
    input_root = Path(args.input_root).resolve()
    baseline_root = Path(args.baseline_root).resolve() if args.baseline_root else None
    run_root_input = Path(args.run_root)
    stage = getattr(args, "stage", "R4-A")
    comparison_profile = getattr(args, "comparison_profile", "C6")
    entry = getattr(args, "entry", "cli")
    if entry not in ("cli", "legacy"):
        raise ReplaySafetyError(f"unsupported entry: {entry!r}")
    if not (runtime_source_root / "src/azimuth").is_dir():
        raise ReplaySafetyError(f"runtime source root has no src/azimuth: {runtime_source_root}")
    for tool in ("scripts/trace_expanded_src.py", "scripts/compare_expanded_r3b.py"):
        if not (source_root / tool).is_file():
            raise ReplaySafetyError(f"required tool missing under source-root: {source_root / tool}")

    manifest = load_manifest_document(Path(args.asset_manifest))
    assets = _validate_asset_root_entries(asset_root, manifest["entries"], manifest["variant"])
    cases = _validate_fixed_cases(fixed_cases_path, input_root)

    active = resolve_active_audit_root(run_root_input, source_root, explicit=getattr(args, "audit_root", None))
    protected = list(default_protected_roots(source_root, active)) + [runtime_source_root, asset_root, input_root]
    if baseline_root:
        protected.append(baseline_root)
    for extra in args.protected_root or []:
        protected.append(Path(extra).resolve())
    protected = sorted(set(protected))
    run_root = validate_new_output_root(run_root_input, source_root, protected_roots=protected,
                                        active_audit_root=getattr(args, "audit_root", None), label="run-root")
    refuse_historical_audit_target(run_root, source_root, active_audit_root=getattr(args, "audit_root", None))
    validate_root_separation(run_root, source_root=source_root, asset_root=asset_root, input_root=input_root,
                             baseline_root=baseline_root, runtime_source_root=runtime_source_root,
                             active_audit_root=active)

    source_files = []
    for p in sorted((runtime_source_root / "src/azimuth").rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.suffix == ".py" or p.name == "runtime_assets.json":
            rel = p.relative_to(runtime_source_root).as_posix()
            source_files.append({"rel": rel, "source": str(p), "sha256": sha_file(p)})
    if "src/azimuth/__init__.py" not in {x["rel"] for x in source_files} or "src/azimuth/cli/expanded.py" not in {x["rel"] for x in source_files}:
        raise ReplaySafetyError("runtime source missing src/azimuth/__init__.py or cli/expanded.py")
    include_legacy = bool(getattr(args, "with_legacy", False) or entry == "legacy")
    legacy_meta = None
    if include_legacy:
        lp = runtime_source_root / "legacy/expanded/predict.py"
        if not lp.is_file():
            raise ReplaySafetyError(f"legacy wrapper missing: {lp}")
        legacy_meta = {"rel": "legacy/expanded/predict.py", "source": str(lp), "sha256": sha_file(lp)}

    run_root.mkdir(parents=False, exist_ok=False)
    env_root = run_root / "env"
    env_asset_dir = env_root / "expanded_runtime"
    (env_root / "src/azimuth").mkdir(parents=True, exist_ok=False)
    (env_root / "inputs").mkdir(parents=True, exist_ok=False)
    (env_root / "run_outputs").mkdir(parents=True, exist_ok=False)
    (env_root / "cwd").mkdir(parents=True, exist_ok=False)
    (run_root / "logs").mkdir(parents=True, exist_ok=False)
    (run_root / "cases").mkdir(parents=True, exist_ok=False)
    if args.trace:
        (run_root / "traces").mkdir(parents=True, exist_ok=False)

    copied_sources, copied_assets, copied_inputs = {}, {}, {}
    for item in source_files:
        copied_sources[item["rel"]] = _copy_new_file(item["source"], env_root / item["rel"], item["sha256"], f"runtime source {item['rel']}")
    if legacy_meta:
        copied_sources[legacy_meta["rel"]] = _copy_new_file(legacy_meta["source"], env_root / legacy_meta["rel"], legacy_meta["sha256"], "legacy wrapper")
    for item in assets:
        copied_assets[item["logical_id"]] = {**item, **_copy_new_file(item["source"], env_asset_dir / item["path"], item["sha256"], f"asset {item['logical_id']}"), "manifest_relative_path": item["path"]}
    manifest_copy = env_asset_dir / "manifest.json"
    _copy_new_file(manifest["manifest_path"], manifest_copy, manifest["manifest_sha256"], "runtime asset manifest")
    for case in cases:
        lid = case["logical_id"]
        cdest = env_root / "inputs" / lid
        cdest.mkdir(parents=True, exist_ok=False)
        _copy_new_file(case["cameras_source"], cdest / "cameras.json", case["cameras_sha256"], f"cameras {lid}")
        images = []
        for img in case["images"]:
            idest = cdest / img["image"]
            _copy_new_file(img["source"], idest, img["sha256"], f"image {lid}/{img['image']}")
            images.append({"camera_id": img["camera_id"], "image": img["image"], "sha256": img["sha256"], "destination": str(idest)})
        copied_inputs[lid] = {"logical_id": lid, "destination": str(cdest), "cameras_sha256": case["cameras_sha256"], "images": images}

    receipt = {
        "schema_version": 1, "stage": stage, "utc": datetime.now(timezone.utc).isoformat(),
        "run_root": str(run_root), "source_root": str(source_root), "runtime_source_root": str(runtime_source_root),
        "asset_root": str(asset_root), "asset_manifest": str(manifest["manifest_path"]),
        "manifest_sha256": manifest["manifest_sha256"], "manifest_variant": manifest["variant"],
        "fixed_cases": str(fixed_cases_path), "input_root": str(input_root),
        "baseline_root": str(baseline_root) if baseline_root else None,
        "execution_group": args.group, "comparison_profile": comparison_profile,
        "entry": entry, "active_audit_root": str(active) if active else None,
        "legacy_wrapper_copied": bool(legacy_meta), "legacy_wrapper_sha256": legacy_meta["sha256"] if legacy_meta else None,
        "copy_mode": "copy_only_no_hardlinks_no_deletion",
        "protected_roots_checked": [str(p) for p in protected],
        "source_files": copied_sources, "assets": copied_assets, "inputs": copied_inputs,
    }
    (run_root / "prepare_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    case_results, failures = [], []
    for case in cases:
        lid = case["logical_id"]
        case_dir = env_root / "inputs" / lid
        dest = env_root / "run_outputs" / lid
        if dest.exists():
            raise ReplaySafetyError(f"destination already exists unexpectedly: {dest}")
        if entry == "legacy":
            base_cmd = [sys.executable, "-X", "utf8", "-B", str(env_root / "legacy/expanded/predict.py")]
            include_pythonpath = False
        else:
            base_cmd = [sys.executable, "-X", "utf8", "-B", "-m", "azimuth.cli.expanded"]
            include_pythonpath = True
        normal_cmd = base_cmd + ["--case", str(case_dir), "--destination", str(dest),
                                 "--asset-root", str(env_asset_dir), "--asset-manifest", str(manifest_copy),
                                 "--project-root", str(env_root)]
        start = time.perf_counter()
        if args.trace:
            trace_dir = run_root / "traces" / lid
            cmd = [sys.executable, "-X", "utf8", "-B", str(source_root / "scripts/trace_expanded_src.py"),
                   "--project-root", str(env_root)]
            if entry == "legacy":
                cmd += ["--entry-script", str(env_root / "legacy/expanded/predict.py")]
            else:
                cmd += ["--entry-module", "azimuth.cli.expanded"]
            cmd += ["--case", str(case_dir), "--destination", str(dest),
                    "--asset-root", str(env_asset_dir), "--asset-manifest", str(manifest_copy),
                    "--trace-dir", str(trace_dir), "--group", args.group,
                    "--stage", stage, "--comparison-profile", comparison_profile,
                    "--case-id", lid, "--run-id", args.run_id + "_" + lid]
        else:
            trace_dir = None
            cmd = normal_cmd
        proc = subprocess.run(cmd, cwd=str(env_root / "cwd"), env=_clean_subprocess_env(env_root, include_pythonpath=include_pythonpath),
                              capture_output=True, timeout=args.timeout_seconds)
        elapsed = time.perf_counter() - start
        stdout_text = proc.stdout.decode("utf-8", errors="replace")
        stderr_text = proc.stderr.decode("utf-8", errors="replace")
        if args.trace and (trace_dir / "run_result.json").is_file():
            tr = json.loads((trace_dir / "run_result.json").read_text(encoding="utf-8"))
            exit_code = int(tr["exit_code"])
            stdout_text = (trace_dir / "stdout.txt").read_text(encoding="utf-8") if (trace_dir / "stdout.txt").is_file() else ""
            stderr_text = (trace_dir / "stderr.txt").read_text(encoding="utf-8") if (trace_dir / "stderr.txt").is_file() else stderr_text
        else:
            exit_code = int(proc.returncode)
        out_log = run_root / "logs" / f"{lid}.stdout.txt"
        err_log = run_root / "logs" / f"{lid}.stderr.txt"
        out_log.write_bytes(stdout_text.encode("utf-8"))
        err_log.write_bytes(stderr_text.encode("utf-8"))
        outputs = {}
        for name in ("pose.npz", "mesh.npz", "checks.json"):
            p = dest / name
            outputs[name] = {"path": str(p), "exists": p.is_file(), "sha256": sha_file(p) if p.is_file() else None, "bytes": p.stat().st_size if p.is_file() else None}
        result = {
            "logical_id": lid, "entry": entry, "command": cmd, "cwd": str(env_root / "cwd"),
            "exit_code": exit_code, "wrapper_returncode": proc.returncode, "elapsed_seconds": elapsed,
            "stdout_text": stdout_text, "stderr_text": stderr_text, "stdout_log": str(out_log), "stderr_log": str(err_log),
            "outputs": outputs, "trace_dir": str(trace_dir) if trace_dir else None,
        }
        if exit_code not in (0, 2) or not all(v["exists"] for v in outputs.values()):
            failures.append({"kind": "run_failed", "logical_id": lid, "exit_code": exit_code, "detail": stderr_text[-500:]})
        (run_root / "cases" / f"{lid}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        case_results.append(result)
        print(lid, "exit", exit_code, "seconds", round(elapsed, 3), "entry", entry, flush=True)

    # Seal inference outputs before any golden/baseline read.
    sealed_receipt = {
        "schema_version": 1, "stage": stage, "utc": datetime.now(timezone.utc).isoformat(),
        "entry": entry, "execution_group": args.group, "comparison_profile": comparison_profile,
        "case_count": len(case_results),
        "outputs_sealed_before_baseline_read": True,
        "cases": [{
            "logical_id": r["logical_id"], "exit_code": r["exit_code"],
            "stdout_sha256": hashlib.sha256(r["stdout_text"].encode("utf-8")).hexdigest(),
            "outputs": r["outputs"], "trace_dir": r["trace_dir"],
        } for r in case_results],
    }
    (run_root / "sealed_outputs_receipt.json").write_text(json.dumps(sealed_receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    baseline_read_after_sealing = False
    if baseline_root:
        if not baseline_root.is_dir():
            failures.append({"kind": "baseline_missing", "detail": str(baseline_root)})
        else:
            baseline_read_after_sealing = True
            baseline_cases = {c["logical_id"]: _load_baseline_case(baseline_root, c["logical_id"]) for c in cases}
            compare_mod = _load_module("compare_expanded_r3b_safe", source_root / "scripts/compare_expanded_r3b.py")
            for result in case_results:
                lid = result["logical_id"]
                old = baseline_cases[lid]
                dest = env_root / "run_outputs" / lid
                try:
                    cmp_res = compare_mod.compare_final_outputs(old["output_dir"], dest, old["stdout_text"],
                                                                result["stdout_text"], old["exit_code"], result["exit_code"])
                    result["comparison"] = cmp_res
                except Exception as exc:
                    result["comparison_error"] = f"{type(exc).__name__}: {exc}"
                    failures.append({"kind": "final_equivalence", "logical_id": lid, "detail": str(exc)})

    final_rows = []
    if baseline_root:
        fields = ["case_id", "status", "method", "collision_free", "seat_supported", "joint_drift_mm",
                  "image_error_px_before", "image_error_px_after", "max_abs_diff", "pose_container_file_sha_equal",
                  "pose_container_metadata_equal", "mesh_container_file_sha_equal", "mesh_container_metadata_equal",
                  "checks_exact", "stdout_effective_exact", "exit_exact", "old_exit", "new_exit", "detail"]
        for result in case_results:
            if "comparison" in result:
                c = result["comparison"]
                final_rows.append({
                    "case_id": result["logical_id"], "status": c["status"], "method": c["method"], "collision_free": c["collision_free"],
                    "seat_supported": c["seat_supported"], "joint_drift_mm": c["joint_drift_mm"],
                    "image_error_px_before": c["image_error_px_before"], "image_error_px_after": c["image_error_px_after"],
                    "max_abs_diff": c["max_abs_diff"], "pose_container_file_sha_equal": c["pose"]["container_file_sha_equal"],
                    "pose_container_metadata_equal": c["pose"]["container_metadata_equal"],
                    "mesh_container_file_sha_equal": c["mesh"]["container_file_sha_equal"],
                    "mesh_container_metadata_equal": c["mesh"]["container_metadata_equal"],
                    "checks_exact": c["checks_exact"], "stdout_effective_exact": c["stdout_effective_exact"],
                    "exit_exact": c["exit_exact"], "old_exit": c["old_exit"], "new_exit": c["new_exit"], "detail": "",
                })
            else:
                final_rows.append({"case_id": result["logical_id"], "status": "FAIL", "detail": result.get("comparison_error", "missing comparison")})
        with open(run_root / "final_equivalence.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
            for row in final_rows:
                w.writerow({k: row.get(k, "") for k in fields})
        summary = {"schema_version": 1, "stage": stage, "row_count": len(final_rows),
                   "status_counts": {s: sum(1 for r in final_rows if r["status"] == s) for s in ("PASS", "FAIL")},
                   "failures": failures, "baseline_read_after_sealing": baseline_read_after_sealing,
                   "execution_group": args.group, "comparison_profile": comparison_profile}
        (run_root / "final_equivalence_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if failures:
            (run_root / "first_difference.json").write_text(json.dumps({"stage": stage, "execution_group": args.group, "comparison_profile": comparison_profile,
                                                                         "first_failure": failures[0], "failures": failures}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_doc = {
        "schema_version": 1, "stage": stage, "status": "PASS" if not failures else "FAIL",
        "utc": datetime.now(timezone.utc).isoformat(), "run_root": str(run_root), "manifest_variant": manifest["variant"],
        "manifest_sha256": manifest["manifest_sha256"], "entry": entry, "execution_group": args.group,
        "comparison_profile": comparison_profile, "case_count": len(case_results),
        "baseline_root": str(baseline_root) if baseline_root else None,
        "baseline_read_after_sealing": baseline_read_after_sealing,
        "case_results": [{k: v for k, v in r.items() if k not in ("stdout_text", "stderr_text", "comparison")} for r in case_results],
        "failures": failures, "deletion_performed": False,
    }
    (run_root / "run_summary.json").write_text(json.dumps(summary_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if not failures else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="repository/tool root (read-only tools and protection)")
    parser.add_argument("--runtime-source-root", type=Path, default=None, help="optional archived source root containing src/azimuth")
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--fixed-cases", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True, help="brand-new output root; must not exist")
    parser.add_argument("--baseline-root", type=Path, default=None, help="read-only baseline outputs root; read only after sealing")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--with-legacy", action="store_true")
    parser.add_argument("--entry", choices=("cli", "legacy"), default="cli")
    parser.add_argument("--audit-root", type=Path, default=None, help="explicit active unsealed stage audit root")
    parser.add_argument("--protected-root", type=Path, action="append", default=[])
    parser.add_argument("--group", default="R3C")
    parser.add_argument("--stage", default="R4-A")
    parser.add_argument("--comparison-profile", default="C6")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    args = parser.parse_args(argv)
    args.source_root = args.source_root or ROOT
    if args.runtime_source_root is None:
        args.runtime_source_root = args.source_root
    if args.run_id is None:
        args.run_id = "safe_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        return run_safe_replay(args)
    except ReplaySafetyError as exc:
        print(f"R3C_REPLAY_REJECTED: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
