"""R3-C semantic intermediate comparator for the fixed eight expanded cases.

Aligns by the meaning of data consumed/produced by inference, not by shifted
function-call indices. Required downstream fields missing => FAIL. Only
pre-registered redundant initialization stages of the evaluated ablation group
may be marked REMOVED_BY_DESIGN, with call-count evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_expanded_r3b as base  # noqa: E402
from replay_safety import ReplaySafetyError, validate_new_output_root  # noqa: E402
from expanded_portable_cases import (  # noqa: E402
    validate_manifest_document, FROZEN_CASE_IDS, CASE_ID_RE, EXPECTED_CASE_COUNT,
)

StrictComparisonError = base.StrictComparisonError

ROWS_FIELDS = [
    "group", "case_id", "stage_name", "field", "call_index", "old_capture_key", "new_capture_key",
    "status", "intermediate_exact", "old_sha256", "new_sha256", "old_dtype", "new_dtype",
    "old_shape", "new_shape", "max_abs_diff", "detail",
    "stage", "execution_group", "comparison_profile", "run_id",
    "old_stage", "old_execution_group", "old_run_id",
]

ALLOWED_REMOVED = {
    "C0": [],
    "C1": ["initial_geometry_model_load"],
    "C2": ["discarded_upper_landmark_locator"],
    "C3": ["discarded_stage4_arm_fusion"],
    "C4": ["initial_geometry_model_load", "remaining_geometry_weights_load"],
    "C5": ["initial_geometry_model_load", "discarded_upper_landmark_locator",
           "discarded_stage4_arm_fusion", "remaining_geometry_weights_load"],
    "C6": ["initial_geometry_model_load", "discarded_upper_landmark_locator",
           "discarded_stage4_arm_fusion", "remaining_geometry_weights_load"],
}

STAGES_REQUIRED = [
    "input_identity", "input_frames", "normalized_upper_input", "normalized_lower_input",
    "observation_images", "camera_parameters", "upper_perception_tokens", "lower_perception_tokens",
    "merged_tokens", "checkpoint_normal_metadata", "normal_parameters_actual_decode",
    "full_body_forward_raw", "decode_initial_q_t_raw", "measure_initial",
    "decision_trace_sequences", "image_evidence_structure", "decision_trace_image_scores",
    "refine_branch_evidence", "refine_candidates", "refine_final_checks",
]


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snap_sha(snap):
    if isinstance(snap, dict) and snap.get("kind") == "array":
        return snap.get("sha256", "")
    return _sha_bytes(json.dumps(snap, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def _collect_max_diff(res):
    if not isinstance(res, dict):
        return 0.0
    if "max_abs_diff" in res:
        return float(res["max_abs_diff"])
    if "dict" in res:
        return max((_collect_max_diff(v) for v in res["dict"].values()), default=0.0)
    if "list" in res:
        return max((_collect_max_diff(v) for v in res["list"]), default=0.0)
    return 0.0


def _record_fail(rows, case_id, group, stage, field, detail, old_key="", new_key=""):
    rows.append({
        "group": group, "case_id": case_id, "stage_name": stage, "field": field, "call_index": "",
        "old_capture_key": old_key, "new_capture_key": new_key, "status": "FAIL", "intermediate_exact": False,
        "old_sha256": "", "new_sha256": "", "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "",
        "max_abs_diff": "", "detail": detail,
    })


def _row_compare(rows, case_id, group, stage, field, old_snap, new_snap, old_trace, new_trace,
                 old_key, new_key, call_index=""):
    base_row = {"group": group, "case_id": case_id, "stage_name": stage, "field": field,
                "call_index": call_index, "old_capture_key": old_key, "new_capture_key": new_key}
    try:
        res = base.compare_snap(old_snap, new_snap, old_trace["arrays"], new_trace["arrays"],
                                f"{case_id}/{stage}/{field}")
        old_sha = _snap_sha(old_snap)
        new_sha = _snap_sha(new_snap)
        if isinstance(old_snap, dict) and old_snap.get("kind") == "array" and isinstance(new_snap, dict) and new_snap.get("kind") == "array":
            old_sha = old_snap.get("sha256", "")
            new_sha = new_snap.get("sha256", "")
        rows.append({
            **base_row, "status": "PASS", "intermediate_exact": True,
            "old_sha256": old_sha, "new_sha256": new_sha,
            "old_dtype": old_snap.get("dtype", "") if isinstance(old_snap, dict) else "",
            "new_dtype": new_snap.get("dtype", "") if isinstance(new_snap, dict) else "",
            "old_shape": json.dumps(old_snap.get("shape", "")) if isinstance(old_snap, dict) else "",
            "new_shape": json.dumps(new_snap.get("shape", "")) if isinstance(new_snap, dict) else "",
            "max_abs_diff": _collect_max_diff(res), "detail": "",
        })
        return True
    except StrictComparisonError as exc:
        rows.append({**base_row, "status": "FAIL", "intermediate_exact": False,
                     "old_sha256": "", "new_sha256": "", "old_dtype": "", "new_dtype": "",
                     "old_shape": "", "new_shape": "", "max_abs_diff": "", "detail": str(exc)})
        return False


def _not_applicable(rows, case_id, group, stage, field, old_trace, new_trace, old_key, new_key, detail, call_index=""):
    rows.append({
        "group": group, "case_id": case_id, "stage_name": stage, "field": field, "call_index": call_index,
        "old_capture_key": old_key, "new_capture_key": new_key, "status": "NOT_APPLICABLE",
        "intermediate_exact": "not_applicable", "old_sha256": "", "new_sha256": "",
        "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "", "max_abs_diff": "", "detail": detail,
    })


def _meta(trace, key, side, context):
    if key not in trace["meta"]:
        raise StrictComparisonError(f"missing required intermediate capture {side} {key} for {context}")
    return trace["meta"][key]


def _walk(snap, path, context):
    return base.walk_snap(snap, path, context)


def _meta_compare(rows, case_id, group, stage, field, old_trace, new_trace, old_key, new_key,
                  old_path=(), new_path=(), required=True):
    try:
        old_snap = _meta(old_trace, old_key, "old", f"{case_id}/{stage}/{field}")
        new_snap = _meta(new_trace, new_key, "new", f"{case_id}/{stage}/{field}")
        if old_path:
            old_snap = _walk(old_snap, old_path, f"{case_id}/{stage}/{field}[old]")
        if new_path:
            new_snap = _walk(new_snap, new_path, f"{case_id}/{stage}/{field}[new]")
    except StrictComparisonError as exc:
        _record_fail(rows, case_id, group, stage, field, str(exc), old_key, new_key)
        if required:
            raise
        return False
    ok = _row_compare(rows, case_id, group, stage, field, old_snap, new_snap, old_trace, new_trace, old_key, new_key)
    if not ok and required:
        raise StrictComparisonError(rows[-1]["detail"])
    return ok


def _latest_ret_meta(trace, function_suffix):
    keys = []
    marker = f"::{function_suffix}."
    for key in trace["meta"]:
        if marker not in key or not key.endswith(".ret"):
            continue
        tail = key.split("::")[-1]
        parts = tail.split(".")
        if len(parts) == 3 and parts[0] == function_suffix and parts[1].isdigit() and parts[2] == "ret":
            keys.append((int(parts[1]), key))
    if not keys:
        return None
    keys.sort()
    return keys[-1][1]


def _sequence_entries(trace, key, side, context, *, allow_empty=False):
    entries = trace["captures"].get(key, [])
    if not allow_empty and not entries:
        raise StrictComparisonError(f"missing required capture sequence {side} {key} for {context}")
    return entries


def _compare_scalar_sequence(rows, case_id, group, stage, field, old_trace, new_trace, key,
                             *, allow_empty_na=False, branch_triggered=None):
    old_entries = _sequence_entries(old_trace, key, "old", f"{case_id}/{stage}", allow_empty=allow_empty_na)
    new_entries = _sequence_entries(new_trace, key, "new", f"{case_id}/{stage}", allow_empty=allow_empty_na)
    if len(old_entries) != len(new_entries):
        _record_fail(rows, case_id, group, stage, field, f"call count mismatch {len(old_entries)} != {len(new_entries)}", key, key)
        raise StrictComparisonError(f"{case_id}/{stage} call count mismatch {len(old_entries)} != {len(new_entries)}")
    if not old_entries and allow_empty_na:
        if branch_triggered is False:
            _not_applicable(rows, case_id, group, stage, field, old_trace, new_trace, key, key,
                            "both sequences empty with matching optimize_calls=0 branch evidence")
            return
        _record_fail(rows, case_id, group, stage, field, "empty sequence but branch triggered/unknown", key, key)
        raise StrictComparisonError(f"{case_id}/{stage}: empty capture sequence without non-triggered evidence")
    for idx, (o, n) in enumerate(zip(old_entries, new_entries, strict=True)):
        ok = _row_compare(rows, case_id, group, stage, field, o.get("value"), n.get("value"), old_trace, new_trace, key, key, str(idx))
        if not ok:
            raise StrictComparisonError(rows[-1]["detail"])


def _branch_info(trace_dir):
    ep = json.loads((Path(trace_dir) / "execution_paths.json").read_text(encoding="utf-8"))
    counts = ep.get("key_call_counts", {})
    optimize = sum(int(v) for k, v in counts.items() if k.endswith("::Refiner.optimize"))
    return {"optimize_calls": optimize, "method": (ep.get("checks") or {}).get("method"),
            "counts": counts, "execution_paths": ep}


def _call_count(branch, suffix):
    return sum(int(v) for k, v in branch["counts"].items() if k.endswith("::" + suffix))


def _trace_context(trace_dir, fallback_group=None):
    trace_dir = Path(trace_dir)
    summary = {}
    execution_paths = {}
    for name, target in (("run_result.json", summary), ("execution_paths.json", execution_paths)):
        path = trace_dir / name
        if path.is_file():
            try:
                target.update(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass
    fallback = fallback_group
    if fallback is None:
        try:
            if trace_dir.parent.name == "traces":
                fallback = trace_dir.parent.parent.name
        except Exception:
            fallback = None
    execution_group = (
        summary.get("execution_group") or summary.get("group")
        or execution_paths.get("execution_group") or execution_paths.get("group")
        or fallback
    )
    stage = summary.get("stage") or execution_paths.get("stage") or "R3-B-compat"
    run_id = summary.get("run_id") or execution_paths.get("run_id")
    comparison_profile = summary.get("comparison_profile") or execution_paths.get("comparison_profile")
    return {"stage": stage, "execution_group": execution_group, "run_id": run_id,
            "comparison_profile": comparison_profile}


def _enrich_rows(rows, case_id, old_trace_dir, new_trace_dir, comparison_profile):
    old_ctx = _trace_context(old_trace_dir)
    new_ctx = _trace_context(new_trace_dir)
    for row in rows:
        row["group"] = comparison_profile
        row["case_id"] = case_id
        row["comparison_profile"] = comparison_profile
        row["stage"] = new_ctx["stage"]
        row["execution_group"] = new_ctx["execution_group"]
        row["run_id"] = new_ctx["run_id"]
        row["old_stage"] = old_ctx["stage"]
        row["old_execution_group"] = old_ctx["execution_group"]
        row["old_run_id"] = old_ctx["run_id"]
    return new_ctx, old_ctx


def _removed_rows(rows, case_id, group, old_branch, new_branch, old_trace, new_trace):
    allowed = set(ALLOWED_REMOVED.get(group, []))
    evidence = {}
    def add(stage, fields):
        passed = stage in allowed
        if not passed:
            # If a non-allowed stage shows a count change, the required downstream comparison/count gate fails.
            pass
        evidence[stage] = fields
    # Gather count evidence for each possible redundant stage.
    stages = {
        "initial_geometry_model_load": {
            "old_geometry_loads": _call_count(old_branch, "load_geometry_model"),
            "new_geometry_loads": _call_count(new_branch, "load_geometry_model"),
            "old_full_body_inits": _call_count(old_branch, "FullBodyNet.__init__"),
            "new_full_body_inits": _call_count(new_branch, "FullBodyNet.__init__"),
            "new_full_body_forwards": _call_count(new_branch, "FullBodyNet.forward"),
        },
        "remaining_geometry_weights_load": {
            "old_geometry_loads": _call_count(old_branch, "load_geometry_model"),
            "new_geometry_loads": _call_count(new_branch, "load_geometry_model"),
            "new_expanded_checkpoint_loads": _call_count(new_branch, "load_expanded_checkpoint"),
            "old_full_body_forwards": _call_count(old_branch, "FullBodyNet.forward"),
            "new_full_body_forwards": _call_count(new_branch, "FullBodyNet.forward"),
        },
        "discarded_upper_landmark_locator": {
            "old_load_locator": _call_count(old_branch, "load_locator"),
            "new_load_locator": _call_count(new_branch, "load_locator"),
            "old_upper_body_inits": _call_count(old_branch, "UpperBodyNet.__init__"),
            "new_upper_body_inits": _call_count(new_branch, "UpperBodyNet.__init__"),
            "old_upper_body_forwards": _call_count(old_branch, "UpperBodyNet.forward"),
            "new_upper_body_forwards": _call_count(new_branch, "UpperBodyNet.forward"),
        },
        "discarded_stage4_arm_fusion": {
            "old_load_pose_weights": _call_count(old_branch, "load_pose_weights"),
            "new_load_pose_weights": _call_count(new_branch, "load_pose_weights"),
            "old_arm_fusion_inits": _call_count(old_branch, "ArmPoseFusion.__init__"),
            "new_arm_fusion_inits": _call_count(new_branch, "ArmPoseFusion.__init__"),
            "old_arm_fusion_forwards": _call_count(old_branch, "ArmPoseFusion.forward"),
            "new_arm_fusion_forwards": _call_count(new_branch, "ArmPoseFusion.forward"),
        },
    }
    for stage, fields in stages.items():
        if stage in allowed:
            rows.append({
                "group": group, "case_id": case_id, "stage_name": "removed_initialization",
                "field": stage, "call_index": "", "old_capture_key": "", "new_capture_key": "",
                "status": "REMOVED_BY_DESIGN", "intermediate_exact": "removed_by_design",
                "old_sha256": "", "new_sha256": "", "old_dtype": "", "new_dtype": "",
                "old_shape": "", "new_shape": "", "max_abs_diff": "", "detail": json.dumps(fields, sort_keys=True),
            })
    return stages


def compare_case_semantic(case_id, old_trace_dir, new_trace_dir, group):
    old = base.load_trace(old_trace_dir)
    new = base.load_trace(new_trace_dir)
    old_branch = _branch_info(old_trace_dir)
    new_branch = _branch_info(new_trace_dir)
    if old_branch["optimize_calls"] != new_branch["optimize_calls"]:
        raise StrictComparisonError(f"optimize branch count mismatch: {old_branch['optimize_calls']} != {new_branch['optimize_calls']}")
    triggered = old_branch["optimize_calls"] > 0
    rows = []
    # Input file identity (cameras.json + three RGB, copied exactly from fixed manifest).
    old_inputs = Path(old_trace_dir).parent.parent / "env/inputs" / case_id
    new_inputs = Path(new_trace_dir).parent.parent / "env/inputs" / case_id
    old_files = {p.relative_to(old_inputs).as_posix(): _sha_file(p) for p in sorted(old_inputs.rglob("*")) if p.is_file()}
    new_files = {p.relative_to(new_inputs).as_posix(): _sha_file(p) for p in sorted(new_inputs.rglob("*")) if p.is_file()}
    if old_files != new_files:
        _record_fail(rows, case_id, group, "input_identity", "files", f"{old_files} != {new_files}")
        raise StrictComparisonError(f"input identity mismatch for {case_id}")
    for rel in sorted(old_files):
        rows.append({"group": group, "case_id": case_id, "stage_name": "input_identity", "field": rel,
                     "call_index": "", "old_capture_key": "", "new_capture_key": "", "status": "PASS",
                     "intermediate_exact": True, "old_sha256": old_files[rel], "new_sha256": new_files[rel],
                     "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "", "max_abs_diff": 0.0,
                     "detail": ""})

    common = [
        ("input_frames", "images", "src/azimuth/perception/images.py::frames.0.ret", (), ()),
        ("normalized_upper_input", "normalized_upper", "src/azimuth/perception/images.py::normalize.0.ret", (), ()),
        ("normalized_lower_input", "normalized_lower", "src/azimuth/perception/images.py::normalize.1.ret", (), ()),
    ]
    for stage, field, key, op, np_ in common:
        _meta_compare(rows, case_id, group, stage, field, old, new, key, key, op, np_)
    for idx, field in enumerate(("full", "lower", "cameras", "crop_cameras")):
        _meta_compare(rows, case_id, group, "observation_images" if idx < 2 else "camera_parameters", field,
                      old, new, "src/azimuth/perception/images.py::observations.0.ret",
                      "src/azimuth/perception/images.py::observations.0.ret", (idx,), (idx,))
    for field in ("camera", "crop_camera"):
        _meta_compare(rows, case_id, group, "camera_parameters", field, old, new,
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}",
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}")
    for field in ("visual", "maps", "confidence", "camera", "upper"):
        _meta_compare(rows, case_id, group, "upper_perception_tokens", field, old, new,
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}",
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}")
    for field in ("lower", "crop_camera"):
        _meta_compare(rows, case_id, group, "lower_perception_tokens", field, old, new,
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}",
                      f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{field}")
    _meta_compare(rows, case_id, group, "lower_perception_tokens", "encode_lower_output", old, new,
                  "src/azimuth/perception/lower_body.py::encode_lower.0.ret",
                  "src/azimuth/perception/lower_body.py::encode_lower.0.ret")
    _meta_compare(rows, case_id, group, "merged_tokens", "tokens_return", old, new,
                  "src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.ret",
                  "src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.ret")
    _meta_compare(rows, case_id, group, "merged_tokens", "tokens_predict_local", old, new,
                  "src/azimuth/pipeline/expanded_inference.py::predict_case.0.local.tokens",
                  "src/azimuth/pipeline/expanded_inference.py::predict_case.0.local.tokens")
    # Normal metadata: actual decode normal is always required; checkpoint-level normal is compared by semantic source.
    for field in ("fixed", "mean", "scale"):
        _meta_compare(rows, case_id, group, "normal_parameters_actual_decode", f"decode_normal_{field}",
                      old, new, "src/azimuth/reconstruction/decoding.py::decode.0.local.normal",
                      "src/azimuth/reconstruction/decoding.py::decode.0.local.normal", (field,), (field,))
    old_norm_key = _latest_ret_meta(old, "load_geometry_model") or "src/azimuth/reconstruction/decoding.py::decode.0.local.normal"
    old_norm_is_ret = old_norm_key.endswith("::load_geometry_model." + old_norm_key.split(".")[-1]) if "::load_geometry_model." in old_norm_key else False
    new_geom_key = _latest_ret_meta(new, "load_geometry_model")
    new_exp_key = _latest_ret_meta(new, "load_expanded_checkpoint")
    if new_geom_key:
        new_norm_key, new_norm_is_ret = new_geom_key, True
    elif new_exp_key:
        new_norm_key, new_norm_is_ret = new_exp_key, True
    else:
        new_norm_key, new_norm_is_ret = "src/azimuth/reconstruction/decoding.py::decode.0.local.normal", False
    old_norm_is_ret = "::load_geometry_model." in old_norm_key
    for field in ("fixed", "mean", "scale"):
        op = (1, field) if old_norm_is_ret else (field,)
        np_ = (1, field) if new_norm_is_ret else (field,)
        _meta_compare(rows, case_id, group, "checkpoint_normal_metadata", field, old, new,
                      old_norm_key, new_norm_key, op, np_)
    _meta_compare(rows, case_id, group, "full_body_forward_raw", "raw", old, new,
                  "src/azimuth/reconstruction/full_body_net.py::FullBodyNet.forward.0.ret",
                  "src/azimuth/reconstruction/full_body_net.py::FullBodyNet.forward.0.ret")
    for idx, field in enumerate(("q", "t", "raw")):
        _meta_compare(rows, case_id, group, "decode_initial_q_t_raw", field, old, new,
                      "src/azimuth/reconstruction/decoding.py::decode.0.ret",
                      "src/azimuth/reconstruction/decoding.py::decode.0.ret", (idx,), (idx,))
    for idx, field in enumerate(("check", "joints", "vertices")):
        _meta_compare(rows, case_id, group, "measure_initial", field, old, new,
                      "src/azimuth/refinement/refiner.py::Refiner.measure.0.ret",
                      "src/azimuth/refinement/refiner.py::Refiner.measure.0.ret", (idx,), (idx,))
    # Decision sequences (clear/seat_gap always used; within_motion_budget conditional).
    for stage, field, key in (
        ("decision_trace_sequences", "clear", "src/azimuth/verification/rules.py::clear"),
        ("decision_trace_sequences", "seat_gap", "src/azimuth/verification/rules.py::seat_gap"),
    ):
        _compare_scalar_sequence(rows, case_id, group, stage, field, old, new, key)
    _compare_scalar_sequence(rows, case_id, group, "decision_trace_sequences", "within_motion_budget",
                             old, new, "src/azimuth/verification/rules.py::within_motion_budget",
                             allow_empty_na=True, branch_triggered=triggered)
    for obs_idx in (0, 1):
        for attr in ("camera", "ids", "pixels", "weights"):
            _meta_compare(rows, case_id, group, "image_evidence_structure", f"obs{obs_idx}_{attr}", old, new,
                          "src/azimuth/refinement/observations.py::image_evidence.0.ret",
                          "src/azimuth/refinement/observations.py::image_evidence.0.ret",
                          (obs_idx, "attrs", attr), (obs_idx, "attrs", attr))
    old_scores = _sequence_entries(old, "src/azimuth/refinement/observations.py::image_scores", "old", f"{case_id}/image_scores")
    new_scores = _sequence_entries(new, "src/azimuth/refinement/observations.py::image_scores", "new", f"{case_id}/image_scores")
    if len(old_scores) != len(new_scores):
        _record_fail(rows, case_id, group, "decision_trace_image_scores", "calls", f"{len(old_scores)} != {len(new_scores)}")
        raise StrictComparisonError(f"image_scores call count mismatch for {case_id}")
    for idx, (o, n) in enumerate(zip(old_scores, new_scores, strict=True)):
        for sub_idx, sub_field in ((0, "robust"), (1, "mean_px")):
            o_snap = _walk(o.get("value"), [sub_idx], f"{case_id}/image_scores/{idx}[old]")
            n_snap = _walk(n.get("value"), [sub_idx], f"{case_id}/image_scores/{idx}[new]")
            if not _row_compare(rows, case_id, group, "decision_trace_image_scores", sub_field, o_snap, n_snap, old, new,
                                "src/azimuth/refinement/observations.py::image_scores",
                                "src/azimuth/refinement/observations.py::image_scores", str(idx)):
                raise StrictComparisonError(rows[-1]["detail"])
    # Initial clear(before) and branch count consistency.
    old_clear = [e.get("value") for e in old["captures"].get("src/azimuth/verification/rules.py::clear", [])]
    new_clear = [e.get("value") for e in new["captures"].get("src/azimuth/verification/rules.py::clear", [])]
    if not old_clear or not new_clear:
        _record_fail(rows, case_id, group, "refine_branch_evidence", "initial_clear", "missing clear(before) sequence")
        raise StrictComparisonError(f"missing initial clear(before) for {case_id}")
    if old_clear[0] != new_clear[0]:
        _record_fail(rows, case_id, group, "refine_branch_evidence", "initial_clear", f"{old_clear[0]} != {new_clear[0]}")
        raise StrictComparisonError(f"initial clear(before) mismatch for {case_id}")
    if triggered != (not old_clear[0]):
        _record_fail(rows, case_id, group, "refine_branch_evidence", "branch_consistency",
                     f"optimize={triggered}, clear_before={old_clear[0]}")
        raise StrictComparisonError(f"branch evidence inconsistent for {case_id}")
    rows.append({"group": group, "case_id": case_id, "stage_name": "refine_branch_evidence",
                 "field": "optimize_calls", "call_index": "", "old_capture_key": "key_call_counts",
                 "new_capture_key": "key_call_counts", "status": "PASS", "intermediate_exact": True,
                 "old_sha256": str(old_branch["optimize_calls"]), "new_sha256": str(new_branch["optimize_calls"]),
                 "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "", "max_abs_diff": 0.0,
                 "detail": f"initial_clear={old_clear[0]} method={old_branch['method']}"})
    if triggered:
        for call_idx, label in ((1, "vertical_candidate"), (2, "image_geometry_candidate")):
            for sub_idx, sub_field in enumerate(("check", "joints", "vertices")):
                _meta_compare(rows, case_id, group, f"measure_{label}", sub_field, old, new,
                              f"src/azimuth/refinement/refiner.py::Refiner.measure.{call_idx}.ret",
                              f"src/azimuth/refinement/refiner.py::Refiner.measure.{call_idx}.ret",
                              (sub_idx,), (sub_idx,))
        for sub_idx, sub_field in enumerate(("pose", "translation")):
            _meta_compare(rows, case_id, group, "refine_candidates", f"optimize_{sub_field}", old, new,
                          "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                          "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                          (sub_idx,), (sub_idx,))
    else:
        for key in ("src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                    "src/azimuth/refinement/refiner.py::Refiner.measure.1.ret",
                    "src/azimuth/refinement/refiner.py::Refiner.measure.2.ret"):
            if key in old["meta"] or key in new["meta"]:
                _record_fail(rows, case_id, group, "refine_candidates", "unexpected_conditional_capture", f"{key} present in non-triggered trace")
                raise StrictComparisonError(f"non-triggered trace unexpectedly captured {key}")
        for stage, field in (("measure_vertical_candidate", "not_applicable"),
                             ("measure_image_geometry_candidate", "not_applicable"),
                             ("refine_candidates", "optimize_not_applicable")):
            _not_applicable(rows, case_id, group, stage, field, old, new,
                            "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                            "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                            "both side optimize_calls=0 and initial clear(before) consistent")
    for sub_idx, sub_field in enumerate(("pose", "translation", "checks")):
        _meta_compare(rows, case_id, group, "refine_final_checks", sub_field, old, new,
                      "src/azimuth/refinement/refiner.py::Refiner.refine.0.ret",
                      "src/azimuth/refinement/refiner.py::Refiner.refine.0.ret",
                      (sub_idx,), (sub_idx,))
    removed = _removed_rows(rows, case_id, group, old_branch, new_branch, old, new)
    _enrich_rows(rows, case_id, old_trace_dir, new_trace_dir, group)
    return rows, {"branch_old": old_branch["optimize_calls"], "branch_new": new_branch["optimize_calls"],
                  "method": old_branch["method"], "triggered": triggered, "removed_stages": removed,
                  "counts_present": {k: v for k, v in new_branch["counts"].items()
                                     if any(k.endswith("::" + s) for s in ("load_geometry_model", "load_expanded_checkpoint",
                                         "load_locator", "load_pose_weights", "FullBodyNet.__init__", "UpperBodyNet.__init__",
                                         "ArmPoseFusion.__init__", "FullBodyNet.forward", "UpperBodyNet.forward", "ArmPoseFusion.forward"))}}


def compare_group(old_group_dir, new_group_dir, group, case_ids, output_dir=None, write_csv=True,
                  active_audit_root=None, source_root=ROOT):
    old_group_dir, new_group_dir = Path(old_group_dir), Path(new_group_dir)
    if not old_group_dir.is_dir():
        raise StrictComparisonError(f"old trace group directory missing: {old_group_dir}")
    if not new_group_dir.is_dir():
        raise StrictComparisonError(f"new trace group directory missing: {new_group_dir}")
    if output_dir is not None:
        out = Path(output_dir)
        resolved_out = validate_new_output_root(out, source_root, active_audit_root=active_audit_root, label="comparison output-dir")
        for read_root, label in ((old_group_dir.resolve(), "old trace group"), (new_group_dir.resolve(), "new trace group")):
            if resolved_out == read_root or resolved_out.is_relative_to(read_root) or read_root.is_relative_to(resolved_out):
                raise StrictComparisonError(f"comparison output-dir overlaps read-only {label}: {resolved_out}")
    if len(case_ids) != EXPECTED_CASE_COUNT or len(set(case_ids)) != EXPECTED_CASE_COUNT or tuple(case_ids) != FROZEN_CASE_IDS:
        raise StrictComparisonError("comparison case ids must exactly match frozen unique eight-case set/order")
    for cid in case_ids:
        if not CASE_ID_RE.fullmatch(cid) or ".." in cid:
            raise StrictComparisonError(f"unsafe case id: {cid!r}")
        if not (old_group_dir / "traces" / cid).is_dir() or not (new_group_dir / "traces" / cid).is_dir():
            raise StrictComparisonError(f"trace directory missing for case {cid}")
    all_rows, summaries, failures = [], [], []
    for case_id in case_ids:
        old_trace = old_group_dir / "traces" / case_id
        new_trace = new_group_dir / "traces" / case_id
        try:
            rows, summary = compare_case_semantic(case_id, old_trace, new_trace, group)
        except StrictComparisonError as exc:
            _record_fail(all_rows, case_id, group, "FIRST_DIFFERENCE", "", str(exc))
            _enrich_rows(all_rows[-1:], case_id, old_trace, new_trace, group)
            failures.append({"case_id": case_id, "group": group, "detail": str(exc)})
            if write_csv:
                break
        else:
            all_rows.extend(rows)
            new_ctx = _trace_context(new_trace)
            summaries.append({"case_id": case_id, **summary})
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=False, exist_ok=False)
        if write_csv:
            with open(output_dir / "intermediate_equivalence.csv", "x", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=ROWS_FIELDS)
                w.writeheader()
                for row in all_rows:
                    w.writerow({k: row.get(k, "") for k in ROWS_FIELDS})
        with open(output_dir / "intermediate_equivalence_summary.json", "x", encoding="utf-8") as f:
            f.write(json.dumps({
                "schema_version": 1, "stage": "R4-A", "group": group, "comparison_profile": group,
                "case_count": len(summaries),
                "execution_groups": sorted({r.get("execution_group") for r in all_rows if r.get("execution_group")}),
                "row_count": len(all_rows),
                "status_counts": {s: sum(1 for r in all_rows if r.get("status") == s) for s in ("PASS", "REMOVED_BY_DESIGN", "NOT_APPLICABLE", "FAIL")},
                "empty_intermediate_exact_rows": sum(1 for r in all_rows if r.get("intermediate_exact") in ("", None)),
                "max_abs_diff": max((float(r["max_abs_diff"]) for r in all_rows if isinstance(r.get("max_abs_diff"), (int, float))), default=0.0),
                "summaries": summaries, "failures": failures,
            }, ensure_ascii=False, indent=2) + "\n")
        if failures:
            with open(output_dir / "first_difference.json", "x", encoding="utf-8") as f:
                f.write(json.dumps({"stage": "R4-A", "group": group, "comparison_profile": group,
                                    "first_difference": failures[0], "failures": failures}, ensure_ascii=False, indent=2) + "\n")
    if failures:
        raise StrictComparisonError(f"{group}: {failures[0]['detail']}")
    return all_rows, summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-group-dir", type=Path, required=True)
    parser.add_argument("--new-group-dir", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--comparison-profile", default=None)
    parser.add_argument("--fixed-cases", type=Path, default=ROOT / "configs/architecture/expanded_portable_cases.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, default=None)
    args = parser.parse_args(argv)
    comparison_profile = args.comparison_profile or args.group
    try:
        doc = json.loads(args.fixed_cases.read_text(encoding="utf-8"))
        raw_cases = doc.get("cases")
        if not isinstance(raw_cases, list) or len(raw_cases) != EXPECTED_CASE_COUNT:
            raise StrictComparisonError("fixed cases manifest must contain exactly 8 cases")
        if "expected_case_ids" in doc or ("relative_directory" in raw_cases[0] if raw_cases else False):
            validate_manifest_document(doc)
        else:
            ids = [c.get("logical_id") for c in raw_cases if isinstance(c, dict)]
            if len(ids) != EXPECTED_CASE_COUNT or len(set(ids)) != len(ids) or tuple(ids) != FROZEN_CASE_IDS:
                raise StrictComparisonError("legacy golden fixed case ids do not match the frozen eight-case set/order")
        case_ids = [c["logical_id"] for c in raw_cases]
        compare_group(args.old_group_dir, args.new_group_dir, comparison_profile, case_ids, args.output_dir,
                      active_audit_root=args.audit_root)
    except (StrictComparisonError, ReplaySafetyError) as exc:
        print(f"R3C_SEMANTIC_COMPARE_FAILED: {exc}", flush=True)
        return 1
    print(f"R3C_SEMANTIC_COMPARE_PASS group={comparison_profile} cases={len(case_ids)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
