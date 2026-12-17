"""Classify the 403 historical outputs Python files from per-file records.

Category counts are derived from the migration matrix and registered source
manifest/dynamic trace records; no hardcoded totals are used for pass/fail.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--migration-matrix", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--dynamic-imports", type=Path)
    parser.add_argument("--function-calls", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    args = parser.parse_args(argv)

    manifest = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    formal_closure = {s["path"] for s in manifest["sources"] if s["path"].startswith("outputs/") and s["path"].endswith(".py")}

    imported = {}
    actual_executed = set()
    module_initialized = set()
    if args.dynamic_imports and args.dynamic_imports.exists():
        for row in csv.DictReader(open(args.dynamic_imports, encoding="utf-8")):
            f = row["file"]
            imported[f] = row
            if row["execution_classification"] in ("actual_function_executed", "entry_script_executed", "class_instantiated_only_or_function_init"):
                actual_executed.add(f)
            if int(row.get("top_level_executed_run_count") or 0) > 0:
                module_initialized.add(f)

    rows = []
    for row in csv.DictReader(open(args.migration_matrix, encoding="utf-8")):
        if row.get("record_kind") != "r0_baseline":
            continue
        if row.get("source_branch") != "main":
            continue
        path = row["original_path"]
        if not (path.startswith("outputs/") and path.endswith(".py")):
            continue
        lifecycle = row.get("r0_lifecycle_status", "")
        in_static = path in formal_closure
        if in_static:
            primary = "formal_runtime_static"
        elif lifecycle == "测试":
            primary = "tests"
        elif lifecycle == "待核验":
            primary = "pending_verification"
        else:
            primary = "experiment_related"
        dyn = imported.get(path)
        if primary == "formal_runtime_static":
            if path in actual_executed:
                evidence = "actual_execution_observed_in_fixed_expanded_runs"
            elif path in imported and path in module_initialized:
                evidence = "imported_and_module_initialized_only"
            elif path in imported:
                evidence = "imported_definitions_loaded_only"
            else:
                evidence = "static_import_conditional_or_not_observed"
        elif path in imported:
            evidence = "unexpected_dynamic_import_outside_formal_static_class"
        else:
            evidence = "not_exercised_by_fixed_expanded_runs_static_or_unconfirmed"
        rows.append({
            "path": path,
            "r0_lifecycle_status": lifecycle,
            "primary_category": primary,
            "in_formal_static_closure": in_static,
            "dynamic_imported_fixed_runs": path in imported,
            "dynamic_imported_run_count": imported[path]["imported_run_count"] if path in imported else 0,
            "module_top_level_initialized": path in module_initialized,
            "actual_function_executed": path in actual_executed,
            "execution_evidence": evidence,
            "dependency_evidence_level": ("static_manifest + dynamic_trace" if in_static else "static_inventory_or_pending_runtime_check"),
            "migration_action": row.get("action", ""),
            "future_module": row.get("future_module", ""),
            "note": ("four R2-pending files are in formal static closure; pending count reduced by 4 and formal dependency increased accordingly" if in_static and lifecycle == "待核验" else ""),
        })

    counts = Counter(r["primary_category"] for r in rows)
    evidence_counts = Counter(r["execution_evidence"] for r in rows)
    lifecycle_counts = Counter(r["r0_lifecycle_status"] for r in rows)
    experiment_breakdown = Counter(r["r0_lifecycle_status"] for r in rows if r["primary_category"] == "experiment_related")
    summary = {
        "stage": "R3-A",
        "source": {
            "migration_matrix": str(args.migration_matrix),
            "source_manifest": str(args.source_manifest),
            "dynamic_imports": str(args.dynamic_imports) if args.dynamic_imports else None,
            "function_calls": str(args.function_calls) if args.function_calls else None,
        },
        "derived_total_rows": len(rows),
        "derived_counts": {
            "formal_runtime_static": counts.get("formal_runtime_static", 0),
            "experiment_related": counts.get("experiment_related", 0),
            "tests": counts.get("tests", 0),
            "pending_verification": counts.get("pending_verification", 0),
            "sum": sum(counts.values()),
        },
        "formal_static_closure_outputs_files": sorted(formal_closure),
        "formal_static_closure_count": len(formal_closure),
        "experiment_related_breakdown_by_r0_lifecycle": dict(experiment_breakdown),
        "execution_evidence_counts": dict(evidence_counts),
        "r0_lifecycle_counts": dict(lifecycle_counts),
        "r2_reported_count_error_correction": {
            "r2_reported": {"formal": 15, "other_experiment": 240, "tests": 56, "pending": 92},
            "r3a_recomputed_from_records": {
                "formal": counts.get("formal_runtime_static", 0),
                "other_experiment": counts.get("experiment_related", 0),
                "tests": counts.get("tests", 0),
                "pending": counts.get("pending_verification", 0),
            },
            "reason": "Four R0 待核验 files (arm_ik.py, lift_mesh.py, floor_head.py, resolution_gate.py) are in R2/R3A formal static closure; R2 report incorrectly counted 15 formal all from experiment bucket and left pending 92, instead of 11 experiment +4 pending elevated to formal, reducing pending to 88 and experiment-related to 244.",
            "four_reclassified_files": [r["path"] for r in rows if r["in_formal_static_closure"] and r["r0_lifecycle_status"] == "待核验"],
        },
        "no_hardcoded_totals": "all counts derived by Counter over per-file rows",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    args.summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["derived_counts"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
