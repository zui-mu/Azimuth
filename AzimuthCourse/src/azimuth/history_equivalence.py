"""Post-seal historical equivalence verification (separate from inference)."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

DECISION_FIELDS = ("mode", "chosen", "frozen_hand_route", "applied_route", "motion")
WEIGHT_ASSETS = {"unified.local": "local.pt", "unified.regress900": "regress900.pt",
                 "unified.gate_240": "gate_240.pt", "unified.decoder_30": "decoder_30.pt"}


def _digest(path: Path) -> str:
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify_run_dir(run_dir, baseline_dir, *, comparison_path=None, manifest_path=None):
    """Verify sealed baseline identity/bytes for one run or a demo root, then attach history."""
    run_dir = Path(run_dir).resolve()
    baseline_dir = Path(baseline_dir).resolve()
    manifest_path = Path(manifest_path) if manifest_path else (
        Path(__file__).resolve().parents[2] / "configs" / "assets_manifest.json")
    manifest = _read(manifest_path)
    assets = manifest.get("assets", {})
    if comparison_path is None:
        comparison_path = baseline_dir / "comparison.json"
    comparison_path = Path(comparison_path)
    sealed = _read(comparison_path) if comparison_path.is_file() else None
    baseline_run = _read(baseline_dir / "run.json") if (baseline_dir / "run.json").is_file() else {}
    baseline_assets = baseline_run.get("assets", {})
    if isinstance(baseline_assets, list):
        baseline_assets = {row.get("path", str(i)): row.get("sha256") for i, row in enumerate(baseline_assets)}
    baseline_weights = {}
    for path, sha in baseline_assets.items():
        name = Path(str(path)).name
        baseline_weights[name] = sha
    template_sha = baseline_run.get("template")
    # Determine case directories.
    if (run_dir / "result.npz").is_file() and (run_dir / "run.json").is_file():
        case_dirs = {_read(run_dir / "run.json").get("case", run_dir.name): run_dir}
    else:
        case_dirs = {p.name: p for p in sorted(run_dir.iterdir())
                     if p.is_dir() and (p / "result.npz").is_file() and (p / "run.json").is_file()}
    cases = {}
    for case, case_dir in case_dirs.items():
        checks = {}
        run = _read(case_dir / "run.json")
        current_id = run.get("input_identity", {})
        base_npz = baseline_dir / f"{case}.npz"
        base_trace_path = baseline_dir / f"{case}.json"
        base_trace = _read(base_trace_path) if base_trace_path.is_file() else {}
        base_receipt = base_trace.get("receipt", {})
        base_id = base_receipt.get("input_identity") or base_receipt.get("input_identity", {})
        # Baseline self-consistency: baseline trace receipt NPZ sha must match baseline NPZ bytes.
        baseline_self_ok = bool(
            base_npz.is_file() and base_trace_path.is_file()
            and base_receipt.get("npz", {}).get("sha256") == _digest(base_npz))
        checks["sealed_baseline_self_consistent"] = baseline_self_ok
        checks["baseline_case_files_present"] = base_npz.is_file() and base_trace_path.is_file()
        checks["baseline_source"] = (sealed or {}).get("source", str(baseline_dir))
        # Input identity must match baseline receipt (views, cameras, registration, CAD, frontend assets).
        input_keys = ("camera_ids", "rgb_sha256", "cameras_sha256", "registration_sha256",
                      "cad_sha256", "frontend_version", "frontend_assets_sha256", "fingerprint")
        input_equal = all(current_id.get(k) == base_id.get(k) for k in input_keys)
        checks["input_identity_equal"] = input_equal
        checks["input_identity_compared_keys"] = list(input_keys)
        # Four weights and template must match both baseline run and current course manifest.
        weight_checks = {}
        for logical, filename in WEIGHT_ASSETS.items():
            current_sha = (run.get("model_assets", {}).get(logical) or {}).get("sha256")
            manifest_sha = (assets.get(logical) or {}).get("sha256")
            baseline_sha = baseline_weights.get(filename)
            weight_checks[logical] = bool(current_sha and current_sha == manifest_sha == baseline_sha)
        checks["weights_equal"] = weight_checks
        current_template = (run.get("model_assets", {}).get("smplx_neutral") or {}).get("sha256")
        manifest_template = (assets.get("smplx_neutral") or {}).get("sha256")
        checks["template_equal"] = bool(current_template and current_template == manifest_template == template_sha)
        # 11 arrays: exact field set, shape, dtype and raw bytes.
        arrays = {}
        if base_npz.is_file():
            with np.load(base_npz, allow_pickle=False) as ref, np.load(case_dir / "result.npz", allow_pickle=False) as now:
                arrays["field_set_equal"] = set(ref.files) == set(now.files) == {
                    "faces", "v1_pose", "v1_translation", "v1_packed", "v1_vertices", "v1_joints",
                    "refined_pose", "refined_translation", "refined_packed", "refined_vertices", "refined_joints"}
                arrays["per_array"] = {
                    key: bool(key in now.files and ref[key].shape == now[key].shape
                              and ref[key].dtype == now[key].dtype
                              and ref[key].tobytes() == now[key].tobytes())
                    for key in ref.files}
        checks["arrays"] = arrays
        # 5 decision fields.
        current_decision = _read(case_dir / "decision.json")
        base_decision = {k: base_trace.get(k) for k in DECISION_FIELDS}
        decisions = {k: current_decision.get(k) == base_decision.get(k) for k in DECISION_FIELDS}
        checks["decisions"] = decisions
        equivalent = bool(baseline_self_ok and input_equal and all(weight_checks.values())
                          and checks["template_equal"] and arrays.get("field_set_equal")
                          and all(arrays.get("per_array", {}).values()) and all(decisions.values()))
        case_result = {"equivalent": equivalent, "checks": checks,
                       "historical_joint_success": None, "historical_projection_px": None}
        if equivalent and sealed:
            row = next((r for r in sealed.get("results", []) if r.get("case") == case), None)
            if row is not None:
                case_result["historical_joint_success"] = bool(
                    (row.get("historical_scores") or {}).get("refiner_v2", {}).get("gates", {}).get("joint_success"))
                scores = row.get("historical_scores") or {}
                case_result["historical_projection_px"] = {
                    "v1": scores.get("v1", {}).get("projection_px"),
                    "refined": scores.get("refiner_v2", {}).get("projection_px"),
                }
                case_result["historical_selected"] = row.get("selected")
        elif not equivalent:
            case_result["history_not_attached_reason"] = "identity, weight, input or output equivalence check failed"
        cases[case] = case_result
    all_equiv = bool(cases) and all(row["equivalent"] for row in cases.values())
    result = {
        "schema_version": 1,
        "status": "VERIFIED_EQUIVALENT" if all_equiv else "NOT_EQUIVALENT",
        "denominator": len(cases),
        "output_equivalence_passed": sum(1 for row in cases.values() if row["equivalent"]),
        "historical_joint_passed_count": sum(1 for row in cases.values() if row["historical_joint_success"]),
        "cases": cases,
        "comparison_source": str(comparison_path),
        "baseline_dir": str(baseline_dir),
        "attribution_rule": "historical scores attached only after sealed baseline self-consistency, input identity, four weight/template identity, 11 array bytes, and 5 decision fields all match",
    }
    # Keep summary status interpretation consistent when the caller stores the receipt beside summary.json.
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        summary = _read(summary_path)
        summary["historical_equivalent"] = {
            "status": result["status"],
            "output_equivalence_passed": result["output_equivalence_passed"],
            "historical_joint_passed_count": result["historical_joint_passed_count"],
            "denominator": result["denominator"],
            "source": "historical_equivalence.json",
        }
        for case, row in cases.items():
            if isinstance(summary.get("cases"), dict) and case in summary["cases"]:
                summary["cases"][case].setdefault("evaluation", {})["historical_equivalent"] = (
                    "VERIFIED_EQUIVALENT" if row["equivalent"] else "NOT_EQUIVALENT")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                encoding="utf-8")
    return result, cases
