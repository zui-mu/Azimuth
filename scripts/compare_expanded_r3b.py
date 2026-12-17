"""Strict R3-B comparator for old/new expanded inference final and intermediate outputs.

Missing required fields fail. Empty intermediate_exact is never accepted as pass.
Conditional stages may be NOT_APPLICABLE only when both sides have matching branch evidence.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np


REQUIRED_POSE_FIELDS = (
    "global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
    "left_hand_pose", "right_hand_pose", "transl", "betas", "expression",
    "model_to_chair", "use_pca", "flat_hand_mean",
)
REQUIRED_MESH_FIELDS = ("vertices", "faces", "joints_m")
REQUIRED_CHECKS_FIELDS = (
    "method", "collision_free", "initial", "final", "seat_supported",
    "joint_drift_mm", "image_error_px_before", "image_error_px_after", "image_observations",
)


class StrictComparisonError(AssertionError):
    pass


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_trace(trace_dir):
    trace_dir = Path(trace_dir)
    meta_path = trace_dir / "intermediates.json"
    if not meta_path.is_file():
        raise StrictComparisonError(f"missing intermediates.json in {trace_dir}")
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    arrays = {}
    npz_path = trace_dir / "intermediates.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as archive:
            for key in archive.files:
                arrays[key] = archive[key].copy()
    return {"meta": doc.get("capture_meta", {}), "captures": doc.get("captures", {}), "arrays": arrays}


def snap_array(snap, arrays, context):
    if not isinstance(snap, dict) or snap.get("kind") != "array":
        raise StrictComparisonError(f"missing array field: {context}")
    key = snap.get("array_key")
    if not key or key not in arrays:
        raise StrictComparisonError(f"missing array data for {context}: {key}")
    arr = arrays[key]
    if list(arr.shape) != list(snap.get("shape", [])) or str(arr.dtype) != snap.get("dtype"):
        raise StrictComparisonError(f"array metadata mismatch for {context}")
    return arr


def walk_snap(snap, path, context):
    cur = snap
    for part in path:
        if isinstance(part, int):
            if not isinstance(cur, list) or part >= len(cur):
                raise StrictComparisonError(f"missing index {part} for {context}")
            cur = cur[part]
        else:
            if not isinstance(cur, dict) or part not in cur:
                raise StrictComparisonError(f"missing field {part} for {context}")
            cur = cur[part]
    return cur


def compare_arrays(old_arr, new_arr, context):
    old_arr = np.ascontiguousarray(old_arr)
    new_arr = np.ascontiguousarray(new_arr)
    if old_arr.dtype != new_arr.dtype:
        raise StrictComparisonError(f"dtype mismatch for {context}: {old_arr.dtype} != {new_arr.dtype}")
    if old_arr.shape != new_arr.shape:
        raise StrictComparisonError(f"shape mismatch for {context}: {old_arr.shape} != {new_arr.shape}")
    if np.issubdtype(old_arr.dtype, np.floating) and not np.isfinite(old_arr).all():
        raise StrictComparisonError(f"non-finite old array for {context}")
    if np.issubdtype(new_arr.dtype, np.floating) and not np.isfinite(new_arr).all():
        raise StrictComparisonError(f"non-finite new array for {context}")
    old_sha = sha_bytes(old_arr.tobytes())
    new_sha = sha_bytes(new_arr.tobytes())
    equal_bytes = old_sha == new_sha
    equal_values = bool(np.array_equal(old_arr, new_arr, equal_nan=False))
    if np.issubdtype(old_arr.dtype, np.number) and not np.issubdtype(old_arr.dtype, np.complexfloating):
        diff = np.max(np.abs(old_arr.astype(np.float64) - new_arr.astype(np.float64))) if old_arr.size else 0.0
        max_abs_diff = float(diff)
    else:
        max_abs_diff = 0.0 if equal_values else 1.0
    if not (equal_bytes and equal_values and max_abs_diff == 0.0):
        raise StrictComparisonError(f"array mismatch for {context}: max_abs_diff={max_abs_diff}")
    return {"dtype": str(old_arr.dtype), "shape": list(old_arr.shape), "old_sha256": old_sha,
            "new_sha256": new_sha, "equal_bytes": equal_bytes, "equal_values": equal_values,
            "max_abs_diff": max_abs_diff}


def compare_snap(old_snap, new_snap, old_arrays, new_arrays, context):
    if isinstance(old_snap, dict) and old_snap.get("kind") == "array":
        if not isinstance(new_snap, dict) or new_snap.get("kind") != "array":
            raise StrictComparisonError(f"array/other mismatch for {context}")
        return compare_arrays(snap_array(old_snap, old_arrays, f"{context}[old]"),
                              snap_array(new_snap, new_arrays, f"{context}[new]"), context)
    if isinstance(old_snap, dict):
        if not isinstance(new_snap, dict):
            raise StrictComparisonError(f"dict/other mismatch for {context}")
        if set(old_snap.keys()) != set(new_snap.keys()):
            raise StrictComparisonError(f"dict keys mismatch for {context}: {sorted(old_snap)} != {sorted(new_snap)}")
        values = {}
        for key in sorted(old_snap):
            values[key] = compare_snap(old_snap[key], new_snap[key], old_arrays, new_arrays, f"{context}.{key}")
        return {"dict": values}
    if isinstance(old_snap, list):
        if not isinstance(new_snap, list) or len(old_snap) != len(new_snap):
            raise StrictComparisonError(f"list length/type mismatch for {context}")
        return {"list": [compare_snap(a, b, old_arrays, new_arrays, f"{context}.{i}") for i, (a, b) in enumerate(zip(old_snap, new_snap, strict=True))]}
    if old_snap != new_snap:
        if isinstance(old_snap, (int, float)) and isinstance(new_snap, (int, float)) and not isinstance(old_snap, bool):
            diff = abs(float(old_snap) - float(new_snap))
        else:
            diff = 1.0
        raise StrictComparisonError(f"scalar mismatch for {context}: {old_snap!r} != {new_snap!r} (diff={diff})")
    return {"scalar": old_snap, "max_abs_diff": 0.0}


def zip_container_summary(path):
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        entries = []
        for info in zf.infolist():
            entries.append({
                "filename": info.filename, "date_time": list(info.date_time),
                "compress_type": info.compress_type, "file_size": info.file_size,
                "CRC": info.CRC, "external_attr": info.external_attr,
            })
    return {"file_sha256": sha_file(path), "bytes": path.stat().st_size, "entries": entries}


def compare_npz_file(old_path, new_path, required_fields, label):
    old_path, new_path = Path(old_path), Path(new_path)
    if not old_path.is_file() or not new_path.is_file():
        raise StrictComparisonError(f"missing {label} npz: old={old_path.exists()} new={new_path.exists()}")
    old_container = zip_container_summary(old_path)
    new_container = zip_container_summary(new_path)
    fields = {}
    with np.load(old_path, allow_pickle=False) as old_z, np.load(new_path, allow_pickle=False) as new_z:
        old_keys, new_keys = set(old_z.files), set(new_z.files)
        if old_keys != new_keys:
            raise StrictComparisonError(f"{label} fields mismatch: {sorted(old_keys)} != {sorted(new_keys)}")
        missing = [f for f in required_fields if f not in old_keys]
        if missing:
            raise StrictComparisonError(f"{label} missing required fields: {missing}")
        for key in sorted(old_keys):
            if key not in new_keys:
                raise StrictComparisonError(f"{label} missing field in new: {key}")
            fields[key] = compare_arrays(old_z[key], new_z[key], f"{label}.{key}")
    return {"fields": fields, "old_container": old_container, "new_container": new_container,
            "container_file_sha_equal": old_container["file_sha256"] == new_container["file_sha256"],
            "container_metadata_equal": old_container["entries"] == new_container["entries"],
            "old_file_sha256": old_container["file_sha256"], "new_file_sha256": new_container["file_sha256"],
            "max_abs_diff": max((v["max_abs_diff"] for v in fields.values()), default=0.0)}


def parse_effective_stdout(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            value = ast.literal_eval(line)
        except Exception:
            continue
        if isinstance(value, dict) and set(value.keys()) == {"model", "collision_free", "seat_supported"}:
            return value
    raise StrictComparisonError("stdout has no effective {model, collision_free, seat_supported} result line")


def compare_final_outputs(old_dir, new_dir, old_stdout_text, new_stdout_text, old_exit, new_exit):
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    comparisons = {
        "pose": compare_npz_file(old_dir / "pose.npz", new_dir / "pose.npz", REQUIRED_POSE_FIELDS, "pose"),
        "mesh": compare_npz_file(old_dir / "mesh.npz", new_dir / "mesh.npz", REQUIRED_MESH_FIELDS, "mesh"),
    }
    old_checks_path, new_checks_path = old_dir / "checks.json", new_dir / "checks.json"
    if not old_checks_path.is_file() or not new_checks_path.is_file():
        raise StrictComparisonError("missing checks.json in one side")
    old_checks = json.loads(old_checks_path.read_text(encoding="utf-8"))
    new_checks = json.loads(new_checks_path.read_text(encoding="utf-8"))
    for key in REQUIRED_CHECKS_FIELDS:
        if key not in old_checks or key not in new_checks:
            raise StrictComparisonError(f"checks.json missing required field: {key}")
    if old_checks != new_checks:
        raise StrictComparisonError("checks.json field/value mismatch")
    old_stdout = parse_effective_stdout(old_stdout_text)
    new_stdout = parse_effective_stdout(new_stdout_text)
    if old_stdout != new_stdout:
        raise StrictComparisonError(f"stdout effective result mismatch: {old_stdout!r} != {new_stdout!r}")
    if old_exit != new_exit:
        raise StrictComparisonError(f"exit code mismatch: {old_exit} != {new_exit}")
    max_abs_diff = max(comparisons["pose"]["max_abs_diff"], comparisons["mesh"]["max_abs_diff"])
    return {
        "status": "PASS", "old_dir": str(old_dir), "new_dir": str(new_dir),
        "pose": comparisons["pose"], "mesh": comparisons["mesh"],
        "checks_exact": True, "checks_sha256_old": sha_file(old_checks_path), "checks_sha256_new": sha_file(new_checks_path),
        "method": old_checks["method"], "collision_free": old_checks["collision_free"],
        "seat_supported": old_checks["seat_supported"],
        "joint_drift_mm": old_checks["joint_drift_mm"],
        "image_error_px_before": old_checks["image_error_px_before"],
        "image_error_px_after": old_checks["image_error_px_after"],
        "stdout_effective_exact": True, "stdout_model": old_stdout["model"],
        "stdout_collision_free": old_stdout["collision_free"],
        "stdout_seat_supported": old_stdout["seat_supported"],
        "old_exit": old_exit, "new_exit": new_exit, "exit_exact": True,
        "max_abs_diff": max_abs_diff,
    }


def _collect_max_diff(res):
    if not isinstance(res, dict):
        return 0.0
    if "max_abs_diff" in res:
        return float(res["max_abs_diff"])
    if "dict" in res:
        return max((_collect_max_diff(v) for v in res["dict"].values()), default=0.0)
    if "list" in res:
        return max((_collect_max_diff(v) for v in res["list"]), default=0.0)
    return float(res.get("max_abs_diff", 0.0))


def _snap_sha(snap):
    return sha_bytes(json.dumps(snap, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def _row_compare(rows, case_id, stage, field, old_snap, new_snap, old_trace, new_trace,
                 old_key, new_key, call_index=None):
    base = {
        "case_id": case_id, "stage_name": stage, "field": field, "call_index": "" if call_index is None else call_index,
        "old_capture_key": old_key, "new_capture_key": new_key,
    }
    try:
        res = compare_snap(old_snap, new_snap, old_trace["arrays"], new_trace["arrays"], f"{case_id}/{stage}/{field}")
        old_sha = _snap_sha(old_snap)
        new_sha = _snap_sha(new_snap)
        old_dtype = old_snap.get("dtype", "") if isinstance(old_snap, dict) else ""
        new_dtype = new_snap.get("dtype", "") if isinstance(new_snap, dict) else ""
        old_shape = json.dumps(old_snap.get("shape", "")) if isinstance(old_snap, dict) else ""
        new_shape = json.dumps(new_snap.get("shape", "")) if isinstance(new_snap, dict) else ""
        if isinstance(old_snap, dict) and old_snap.get("kind") == "array" and isinstance(new_snap, dict) and new_snap.get("kind") == "array":
            old_arr = snap_array(old_snap, old_trace["arrays"], f"{case_id}/{stage}/{field}[old]")
            new_arr = snap_array(new_snap, new_trace["arrays"], f"{case_id}/{stage}/{field}[new]")
            old_sha = sha_bytes(old_arr.tobytes())
            new_sha = sha_bytes(new_arr.tobytes())
        row = {**base, "status": "PASS", "intermediate_exact": True, "old_sha256": old_sha, "new_sha256": new_sha,
               "old_dtype": old_dtype, "new_dtype": new_dtype, "old_shape": old_shape, "new_shape": new_shape,
               "max_abs_diff": _collect_max_diff(res), "detail": ""}
        rows.append(row)
        return row
    except StrictComparisonError as exc:
        rows.append({**base, "status": "FAIL", "intermediate_exact": False, "old_sha256": "", "new_sha256": "",
                     "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "", "max_abs_diff": "",
                     "detail": str(exc)})
        raise


def _not_applicable_row(rows, case_id, stage, field, old_trace, new_trace, old_key, new_key, detail, call_index=None):
    rows.append({
        "case_id": case_id, "stage_name": stage, "field": field, "call_index": "" if call_index is None else call_index,
        "old_capture_key": old_key, "new_capture_key": new_key, "status": "NOT_APPLICABLE",
        "intermediate_exact": "not_applicable", "old_sha256": "", "new_sha256": "",
        "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "", "max_abs_diff": "",
        "detail": detail,
    })


def _key_snap(trace, key, side, context):
    if key not in trace["meta"]:
        raise StrictComparisonError(f"missing required intermediate capture {side} {key} for {context}")
    return trace["meta"][key]


def _capture_values(trace, key, side, context):
    if key not in trace["captures"]:
        raise StrictComparisonError(f"missing required capture sequence {side} {key} for {context}")
    return trace["captures"][key]


def compare_meta_path(rows, case_id, stage, field, old_trace, new_trace, old_key, new_key, old_path=(), new_path=()):
    old_snap = _key_snap(old_trace, old_key, "old", f"{case_id}/{stage}/{field}")
    new_snap = _key_snap(new_trace, new_key, "new", f"{case_id}/{stage}/{field}")
    if old_path:
        old_snap = walk_snap(old_snap, old_path, f"{case_id}/{stage}/{field}[old]")
    if new_path:
        new_snap = walk_snap(new_snap, new_path, f"{case_id}/{stage}/{field}[new]")
    return _row_compare(rows, case_id, stage, field, old_snap, new_snap, old_trace, new_trace, old_key, new_key)


def _find_optimize_count_from_keycounts(counts):
    total = 0
    for key, value in counts.items():
        if key.endswith("::Refiner.optimize"):
            total += int(value)
    return total


def load_old_branch(r3a_dir, case_id):
    ep = json.loads((Path(r3a_dir) / "execution_paths.json").read_text(encoding="utf-8"))
    runs = ep.get("runs", ep)
    matched = None
    for rid, rec in runs.items():
        if isinstance(rec, dict) and (rec.get("case_id") == case_id or rid == f"B2_{case_id}" or rid.endswith(case_id)):
            matched = rec
            break
    if matched is None:
        raise StrictComparisonError(f"old execution_paths has no branch record for {case_id}")
    counts = matched.get("key_event_call_counts", matched.get("key_call_counts", {}))
    return {"method": matched.get("method"), "optimize_calls": _find_optimize_count_from_keycounts(counts),
            "run_id": matched.get("run_id", case_id)}


def load_new_branch(trace_dir):
    ep_path = Path(trace_dir) / "execution_paths.json"
    if not ep_path.is_file():
        raise StrictComparisonError(f"missing new trace execution_paths.json in {trace_dir}")
    ep = json.loads(ep_path.read_text(encoding="utf-8"))
    return {"method": (ep.get("checks") or {}).get("method"),
            "optimize_calls": _find_optimize_count_from_keycounts(ep.get("key_call_counts", {}))}


def _compare_common_stages(rows, case_id, old, supp, new):
    compare_meta_path(rows, case_id, "input_frames", "images", old, new,
                      "direct_arm_study.py::frames.0.ret", "src/azimuth/perception/images.py::frames.0.ret")
    compare_meta_path(rows, case_id, "normalized_upper_input", "normalized_upper", supp, new,
                      "lift_study.py::normalize.0.ret", "src/azimuth/perception/images.py::normalize.0.ret")
    compare_meta_path(rows, case_id, "normalized_lower_input", "normalized_lower", supp, new,
                      "lift_study.py::normalize.1.ret", "src/azimuth/perception/images.py::normalize.1.ret")
    for idx, field in enumerate(("full", "lower", "cameras", "crop_cameras")):
        compare_meta_path(rows, case_id, "observation_views", field, old, new,
                          "lift_study.py::observations.0.ret", "src/azimuth/perception/images.py::observations.0.ret",
                          [idx], [idx])
    token_pairs = [
        ("upper_visual", "visual"),
        ("upper_maps", "maps"),
        ("upper_confidence", "confidence"),
        ("camera_features_upper", "camera"),
        ("upper_tokens", "upper"),
        ("crop_lower_images", "lower"),
        ("crop_camera_features", "crop_camera"),
    ]
    for stage, local in token_pairs:
        compare_meta_path(rows, case_id, stage, local, old, new,
                          f"refine.py::Refiner.tokens.0.local.{local}",
                          f"src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.local.{local}")
    compare_meta_path(rows, case_id, "encode_lower_output", "lower_features", old, new,
                      "full_body.py::encode_lower.0.ret", "src/azimuth/perception/lower_body.py::encode_lower.0.ret")
    compare_meta_path(rows, case_id, "merged_tokens", "tokens_return", old, new,
                      "refine.py::Refiner.tokens.0.ret", "src/azimuth/pipeline/expanded_inference.py::encode_tokens.0.ret")
    compare_meta_path(rows, case_id, "merged_tokens", "tokens_predict_local", old, new,
                      "refine.py::Refiner.predict.0.local.tokens",
                      "src/azimuth/pipeline/expanded_inference.py::predict_case.0.local.tokens")
    for field in ("fixed", "mean", "scale"):
        compare_meta_path(rows, case_id, "normal_parameters", f"decode_normal_{field}", old, new,
                          "full_body.py::decode.0.local.normal", "src/azimuth/reconstruction/decoding.py::decode.0.local.normal",
                          [field], [field])
    for field in ("fixed", "mean", "scale"):
        compare_meta_path(rows, case_id, "normal_parameters", f"load_geometry_normal_{field}", old, new,
                          "geometry_study.py::load_model.1.ret",
                          "src/azimuth/reconstruction/model_loading.py::load_geometry_model.1.ret",
                          [1, field], [1, field])
    compare_meta_path(rows, case_id, "full_body_forward_raw", "raw", old, new,
                      "full_body.py::FullBodyNet.forward.0.ret",
                      "src/azimuth/reconstruction/full_body_net.py::FullBodyNet.forward.0.ret")
    for idx, field in enumerate(("q", "t", "raw")):
        compare_meta_path(rows, case_id, "decode_initial_q_t_raw", field, old, new,
                          "full_body.py::decode.0.ret", "src/azimuth/reconstruction/decoding.py::decode.0.ret",
                          [idx], [idx])
    for idx, field in enumerate(("check", "joints", "vertices")):
        compare_meta_path(rows, case_id, "measure_initial", field, old, new,
                          "refine.py::Refiner.measure.0.ret",
                          "src/azimuth/refinement/refiner.py::Refiner.measure.0.ret", [idx], [idx])
    for idx, field in enumerate(("pose", "translation", "checks")):
        compare_meta_path(rows, case_id, "refine_final_q_t", field, old, new,
                          "refine.py::Refiner.refine.0.ret",
                          "src/azimuth/refinement/refiner.py::Refiner.refine.0.ret", [idx], [idx])
    for obs_idx in (0, 1):
        for attr in ("camera", "ids", "pixels", "weights"):
            compare_meta_path(rows, case_id, "image_evidence_structure", f"obs{obs_idx}_{attr}", supp, new,
                              "refine.py::image_evidence.0.ret",
                              "src/azimuth/refinement/observations.py::image_evidence.0.ret",
                              [obs_idx, "attrs", attr], [obs_idx, "attrs", attr])


def _compare_scalar_sequence(rows, case_id, stage, field, old, old_key, new, new_key, *,
                             allow_empty_na=False, na_branch_triggered=None):
    if allow_empty_na:
        old_entries = old["captures"].get(old_key, [])
        new_entries = new["captures"].get(new_key, [])
    else:
        old_entries = _capture_values(old, old_key, "old", f"{case_id}/{stage}")
        new_entries = _capture_values(new, new_key, "new", f"{case_id}/{stage}")
    if len(old_entries) != len(new_entries):
        rows.append({
            "case_id": case_id, "stage_name": stage, "field": field, "call_index": "",
            "old_capture_key": old_key, "new_capture_key": new_key, "status": "FAIL", "intermediate_exact": False,
            "old_sha256": "", "new_sha256": "", "old_dtype": "", "new_dtype": "", "old_shape": "", "new_shape": "",
            "max_abs_diff": "", "detail": f"call count mismatch {len(old_entries)} != {len(new_entries)}",
        })
        raise StrictComparisonError(f"{case_id}/{stage} call count mismatch {len(old_entries)} != {len(new_entries)}")
    if not old_entries and allow_empty_na:
        if na_branch_triggered is False:
            _not_applicable_row(rows, case_id, stage, field, old, new, old_key, new_key,
                                "both old and new capture sequences empty with matching non-triggered branch evidence optimize_calls=0")
            return
        raise StrictComparisonError(f"{case_id}/{stage}: empty capture sequence but branch evidence is not non-triggered")
    if allow_empty_na and na_branch_triggered is False and (old_entries or new_entries):
        raise StrictComparisonError(f"{case_id}/{stage}: capture sequence present but branch evidence says not triggered")
    for idx, (old_entry, new_entry) in enumerate(zip(old_entries, new_entries, strict=True)):
        old_value = old_entry.get("value")
        new_value = new_entry.get("value")
        _row_compare(rows, case_id, stage, field, old_value, new_value, old, new, old_key, new_key, call_index=idx)


def _compare_image_scores(rows, case_id, old, new):
    old_key, new_key = "refine.py::image_scores", "src/azimuth/refinement/observations.py::image_scores"
    old_entries = _capture_values(old, old_key, "old", f"{case_id}/image_scores")
    new_entries = _capture_values(new, new_key, "new", f"{case_id}/image_scores")
    if len(old_entries) != len(new_entries):
        raise StrictComparisonError(f"image_scores call count mismatch {len(old_entries)} != {len(new_entries)}")
    for idx, (old_entry, new_entry) in enumerate(zip(old_entries, new_entries, strict=True)):
        old_value = walk_snap(old_entry.get("value"), [0], f"{case_id}/image_scores/{idx}")
        new_value = walk_snap(new_entry.get("value"), [0], f"{case_id}/image_scores/{idx}")
        _row_compare(rows, case_id, "decision_trace_image_scores", "robust", old_value, new_value, old, new,
                     old_key, new_key, call_index=idx)
        old_value = walk_snap(old_entry.get("value"), [1], f"{case_id}/image_scores/{idx}")
        new_value = walk_snap(new_entry.get("value"), [1], f"{case_id}/image_scores/{idx}")
        _row_compare(rows, case_id, "decision_trace_image_scores", "mean_px", old_value, new_value, old, new,
                     old_key, new_key, call_index=idx)


def _compare_sequences(rows, case_id, old, supp, new, branch_triggered):
    _compare_scalar_sequence(rows, case_id, "decision_trace_clear", "clear", old, "refine.py::clear",
                             new, "src/azimuth/verification/rules.py::clear")
    _compare_scalar_sequence(rows, case_id, "decision_trace_seat_gap", "seat_gap", old, "refine.py::seat_gap",
                             new, "src/azimuth/verification/rules.py::seat_gap")
    _compare_scalar_sequence(rows, case_id, "decision_trace_budget", "within_motion_budget",
                             supp, "refine.py::within_motion_budget", new,
                             "src/azimuth/verification/rules.py::within_motion_budget",
                             allow_empty_na=True, na_branch_triggered=branch_triggered)
    _compare_image_scores(rows, case_id, supp, new)


def _compare_conditional(rows, case_id, old, new, branch_old, branch_new):
    if branch_old["optimize_calls"] != branch_new["optimize_calls"]:
        raise StrictComparisonError(
            f"branch optimize count mismatch for {case_id}: old={branch_old['optimize_calls']} new={branch_new['optimize_calls']}")
    triggered = branch_old["optimize_calls"] > 0
    old_clear = [entry.get("value") for entry in _capture_values(old, "refine.py::clear", "old", f"{case_id}/clear")]
    new_clear = [entry.get("value") for entry in _capture_values(new, "src/azimuth/verification/rules.py::clear", "new", f"{case_id}/clear")]
    if not old_clear or not new_clear:
        raise StrictComparisonError(f"missing initial clear(before) branch evidence for {case_id}")
    if old_clear[0] != new_clear[0]:
        raise StrictComparisonError(f"initial clear(before) mismatch for {case_id}: {old_clear[0]} != {new_clear[0]}")
    if triggered != (not old_clear[0]):
        raise StrictComparisonError(f"branch evidence inconsistent for {case_id}: optimize={triggered}, clear_before={old_clear[0]}")
    detail = (f"branch optimize_calls old={branch_old['optimize_calls']} new={branch_new['optimize_calls']}; "
              f"initial clear(before) old={old_clear[0]} new={new_clear[0]}")
    measure_old_key = "refine.py::Refiner.measure"
    measure_new_key = "src/azimuth/refinement/refiner.py::Refiner.measure"
    old_measure = old["captures"].get(measure_old_key, [])
    new_measure = new["captures"].get(measure_new_key, [])
    if triggered:
        for idx, field in ((1, "vertical_candidate"), (2, "image_geometry_candidate")):
            old_k = f"refine.py::Refiner.measure.{idx}.ret"
            new_k = f"src/azimuth/refinement/refiner.py::Refiner.measure.{idx}.ret"
            for sub_idx, sub_field in enumerate(("check", "joints", "vertices")):
                compare_meta_path(rows, case_id, f"measure_{field}", sub_field, old, new,
                                  old_k, new_k, [sub_idx], [sub_idx])
        for sub_idx, sub_field in enumerate(("pose", "translation")):
            compare_meta_path(rows, case_id, "optimize_candidate", sub_field, old, new,
                              "refine.py::Refiner.optimize.0.ret",
                              "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                              [sub_idx], [sub_idx])
    else:
        if len(old_measure) != 1 or len(new_measure) != 1:
            raise StrictComparisonError(
                f"non-triggered branch has unexpected measure calls: old={len(old_measure)} new={len(new_measure)}")
        for key in ("refine.py::Refiner.optimize.0.ret", "refine.py::Refiner.measure.1.ret", "refine.py::Refiner.measure.2.ret"):
            if key in old["meta"]:
                raise StrictComparisonError(f"old non-triggered trace unexpectedly captured {key}")
        for key in ("src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret",
                    "src/azimuth/refinement/refiner.py::Refiner.measure.1.ret",
                    "src/azimuth/refinement/refiner.py::Refiner.measure.2.ret"):
            if key in new["meta"]:
                raise StrictComparisonError(f"new non-triggered trace unexpectedly captured {key}")
        for stage, old_key, new_key in (
            ("measure_vertical_candidate", "refine.py::Refiner.measure.1.ret", "src/azimuth/refinement/refiner.py::Refiner.measure.1.ret"),
            ("measure_image_geometry_candidate", "refine.py::Refiner.measure.2.ret", "src/azimuth/refinement/refiner.py::Refiner.measure.2.ret"),
            ("optimize_candidate", "refine.py::Refiner.optimize.0.ret", "src/azimuth/refinement/refiner.py::Refiner.optimize.0.ret"),
        ):
            _not_applicable_row(rows, case_id, stage, "not_applicable", old, new, old_key, new_key, detail)


def compare_case_intermediates(case_id, old_main_dir, old_supp_dir, new_trace_dir, r3a_dir, new_label="C"):
    old = load_trace(old_main_dir)
    supp = load_trace(old_supp_dir)
    new = load_trace(new_trace_dir)
    branch_old = load_old_branch(r3a_dir, case_id)
    branch_new = load_new_branch(new_trace_dir)
    if branch_old["optimize_calls"] != branch_new["optimize_calls"]:
        raise StrictComparisonError(
            f"branch optimize count mismatch for {case_id}: old={branch_old['optimize_calls']} new={branch_new['optimize_calls']}")
    branch_triggered = branch_old["optimize_calls"] > 0
    rows = []
    _compare_common_stages(rows, case_id, old, supp, new)
    _compare_sequences(rows, case_id, old, supp, new, branch_triggered)
    _compare_conditional(rows, case_id, old, new, branch_old, branch_new)
    for row in rows:
        row["group"] = new_label
    return rows, {"branch_old": branch_old, "branch_new": branch_new,
                  "old_rc": Path(old_main_dir).name, "new_trace_dir": str(new_trace_dir)}


def _load_r3a_old_run(r3a_dir, case_id):
    meta_path = Path(r3a_dir) / "run_meta" / f"A_{case_id}" / "run_result.json"
    if not meta_path.is_file():
        raise StrictComparisonError(f"missing R3-A old A run result for {case_id}: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    output_dir = Path(meta.get("destination", Path(r3a_dir) / "replay_env/run_outputs" / f"A_{case_id}"))
    stdout_path = Path(meta.get("stdout", meta_path.with_name("stdout.txt")))
    if "stdout_text" in meta:
        stdout_text = meta["stdout_text"]
    elif stdout_path.is_file():
        stdout_text = stdout_path.read_text(encoding="utf-8")
    else:
        raise StrictComparisonError(f"missing old stdout for {case_id}")
    return {"run_id": f"A_{case_id}", "group": "A", "output_dir": output_dir,
            "stdout_text": stdout_text, "exit_code": int(meta["exit_code"])}


def _load_group_info(audit_dir, group, case_id, attempts_by_id):
    audit_dir = Path(audit_dir)
    if group in ("B", "D", "C"):
        base = audit_dir / "new_replay_env"
    elif group in ("E",):
        base = audit_dir / "minimal_env"
    elif group in ("OldSupp", "old_supplement"):
        base = audit_dir / "old_supplement_env"
    else:
        raise StrictComparisonError(f"unknown comparison group {group}")
    if group == "B":
        run_id = f"B_{case_id}"
        output_dir = base / "run_outputs" / run_id
        rec = attempts_by_id.get(run_id)
        if rec is None:
            raise StrictComparisonError(f"missing campaign record for {run_id}")
        return {"run_id": run_id, "group": group, "output_dir": output_dir,
                "stdout_text": Path(rec["stdout_path"]).read_text(encoding="utf-8"),
                "exit_code": int(rec["returncode"])}
    if group == "D":
        run_id = f"D_{case_id}"
        output_dir = base / "run_outputs" / run_id
        rec = attempts_by_id.get(run_id)
        if rec is None:
            raise StrictComparisonError(f"missing campaign record for {run_id}")
        return {"run_id": run_id, "group": group, "output_dir": output_dir,
                "stdout_text": Path(rec["stdout_path"]).read_text(encoding="utf-8"),
                "exit_code": int(rec["returncode"])}
    trace_prefix = {"C": f"C_{case_id}", "E": f"E_{case_id}", "OldSupp": f"OldSupp_{case_id}", "old_supplement": f"OldSupp_{case_id}"}[group]
    output_prefix = {"C": f"C_{case_id}", "E": f"E_{case_id}", "OldSupp": f"OldSupp_{case_id}", "old_supplement": f"OldSupp_{case_id}"}[group]
    trace_dir = audit_dir / "traces" / trace_prefix
    result_path = trace_dir / "run_result.json"
    if not result_path.is_file():
        raise StrictComparisonError(f"missing trace run_result.json for {case_id}/{group}: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    stdout_path = trace_dir / "stdout.txt"
    return {"run_id": output_prefix, "group": group, "output_dir": base / "run_outputs" / output_prefix,
            "stdout_text": stdout_path.read_text(encoding="utf-8"),
            "exit_code": int(result["exit_code"]), "trace_dir": str(trace_dir)}


FINAL_CSV_FIELDS = [
    "pair_id", "old_group", "new_group", "case_id", "status", "old_dir", "new_dir",
    "method", "collision_free", "seat_supported", "joint_drift_mm",
    "image_error_px_before", "image_error_px_after", "max_abs_diff",
    "pose_container_file_sha_equal", "pose_container_metadata_equal",
    "pose_old_file_sha256", "pose_new_file_sha256",
    "mesh_container_file_sha_equal", "mesh_container_metadata_equal",
    "mesh_old_file_sha256", "mesh_new_file_sha256",
    "checks_exact", "stdout_effective_exact", "exit_exact", "old_exit", "new_exit", "detail",
]
INTERMEDIATE_CSV_FIELDS = [
    "group", "case_id", "stage_name", "field", "call_index", "old_capture_key", "new_capture_key",
    "status", "intermediate_exact", "old_sha256", "new_sha256", "old_dtype", "new_dtype",
    "old_shape", "new_shape", "max_abs_diff", "detail",
]


def _write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_all(audit_dir, r3a_dir, *, compare_e=True, write_outputs=True):
    audit_dir, r3a_dir = Path(audit_dir), Path(r3a_dir)
    golden = json.loads((r3a_dir / "golden_cases.json").read_text(encoding="utf-8"))
    case_ids = [case["logical_id"] for case in golden["cases"]]
    attempts_path = audit_dir / "campaign_r3b_attempts.json"
    attempts = json.loads(attempts_path.read_text(encoding="utf-8")) if attempts_path.is_file() else []
    attempts_by_id = {row["run_id"]: row for row in attempts}
    infos = {}
    for case_id in case_ids:
        infos[case_id] = {"A": _load_r3a_old_run(r3a_dir, case_id)}
        for group in ("B", "C", "D", "E", "OldSupp"):
            infos[case_id][group] = _load_group_info(audit_dir, group, case_id, attempts_by_id)
    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"),
             ("B", "C"), ("B", "D"), ("B", "E"), ("A", "OldSupp")]
    final_rows, intermediate_rows, intermediate_summaries, failures = [], [], [], []
    for case_id in case_ids:
        for old_group, new_group in pairs:
            old_info, new_info = infos[case_id][old_group], infos[case_id][new_group]
            base_row = {
                "pair_id": f"{old_group}_vs_{new_group}", "old_group": old_group, "new_group": new_group,
                "case_id": case_id, "old_dir": str(old_info["output_dir"]), "new_dir": str(new_info["output_dir"]),
            }
            try:
                result = compare_final_outputs(old_info["output_dir"], new_info["output_dir"],
                                                old_info["stdout_text"], new_info["stdout_text"],
                                                old_info["exit_code"], new_info["exit_code"])
            except StrictComparisonError as exc:
                final_rows.append({**base_row, "status": "FAIL", "detail": str(exc)})
                failures.append({"kind": "final", "old_group": old_group, "new_group": new_group,
                                 "case_id": case_id, "detail": str(exc)})
            else:
                final_rows.append({
                    **base_row, "status": result["status"],
                    "method": result["method"], "collision_free": result["collision_free"],
                    "seat_supported": result["seat_supported"], "joint_drift_mm": result["joint_drift_mm"],
                    "image_error_px_before": result["image_error_px_before"],
                    "image_error_px_after": result["image_error_px_after"],
                    "max_abs_diff": result["max_abs_diff"],
                    "pose_container_file_sha_equal": result["pose"]["container_file_sha_equal"],
                    "pose_container_metadata_equal": result["pose"]["container_metadata_equal"],
                    "pose_old_file_sha256": result["pose"]["old_file_sha256"],
                    "pose_new_file_sha256": result["pose"]["new_file_sha256"],
                    "mesh_container_file_sha_equal": result["mesh"]["container_file_sha_equal"],
                    "mesh_container_metadata_equal": result["mesh"]["container_metadata_equal"],
                    "mesh_old_file_sha256": result["mesh"]["old_file_sha256"],
                    "mesh_new_file_sha256": result["mesh"]["new_file_sha256"],
                    "checks_exact": result["checks_exact"], "stdout_effective_exact": result["stdout_effective_exact"],
                    "exit_exact": result["exit_exact"], "old_exit": result["old_exit"],
                    "new_exit": result["new_exit"], "detail": "",
                })
        old_main = r3a_dir / "trace_runs2" / f"B2_{case_id}"
        old_supp = audit_dir / "traces" / f"OldSupp_{case_id}"
        for group in (("C", "E") if compare_e else ("C",)):
            new_dir = audit_dir / "traces" / f"{group}_{case_id}"
            try:
                rows, summary = compare_case_intermediates(case_id, old_main, old_supp, new_dir, r3a_dir, new_label=group)
            except StrictComparisonError as exc:
                intermediate_rows.append({
                    "group": group, "case_id": case_id, "stage_name": "FIRST_DIFFERENCE", "field": "",
                    "call_index": "", "old_capture_key": "", "new_capture_key": "", "status": "FAIL",
                    "intermediate_exact": False, "detail": str(exc),
                })
                failures.append({"kind": "intermediate", "case_id": case_id, "group": group, "detail": str(exc)})
            else:
                intermediate_rows.extend(rows)
                intermediate_summaries.append({"case_id": case_id, "group": group, **summary})
    if write_outputs:
        _write_csv(audit_dir / "final_equivalence.csv", FINAL_CSV_FIELDS, final_rows)
        _write_csv(audit_dir / "intermediate_equivalence.csv", INTERMEDIATE_CSV_FIELDS, intermediate_rows)
        (audit_dir / "intermediate_equivalence_summary.json").write_text(json.dumps({
            "schema_version": 1, "stage": "R3-B", "row_count": len(intermediate_rows),
            "by_group": {g: sum(1 for r in intermediate_rows if r.get("group") == g) for g in ("C", "E")},
            "status_counts": {s: sum(1 for r in intermediate_rows if r.get("status") == s) for s in ("PASS", "FAIL", "NOT_APPLICABLE")},
            "empty_intermediate_exact_rows": sum(1 for r in intermediate_rows if r.get("intermediate_exact") in ("", None)),
            "summaries": intermediate_summaries,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "final_equivalence_summary.json").write_text(json.dumps({
            "schema_version": 1, "stage": "R3-B", "row_count": len(final_rows),
            "status_counts": {s: sum(1 for r in final_rows if r.get("status") == s) for s in ("PASS", "FAIL")},
            "pairs": sorted({r["pair_id"] for r in final_rows}),
            "case_count": len(case_ids),
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (audit_dir / "comparison_failures.json").write_text(json.dumps({
            "schema_version": 1, "stage": "R3-B", "failures": failures,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if failures:
            first = failures[0]
            (audit_dir / "first_difference.json").write_text(json.dumps({
                "stage": "R3-B", "first_difference": first,
            }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("STRICT_COMPARISON_FAILED", json.dumps(first, ensure_ascii=False), flush=True)
    if failures:
        first = failures[0]
        raise StrictComparisonError(f"{first.get('kind')} {first.get('case_id')} {first.get('group', '')} {first.get('old_group', '')}->{first.get('new_group', '')}: {first.get('detail')}")
    return final_rows, intermediate_rows, intermediate_summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--audit-dir", type=Path, default=root / "outputs/local_audit/architecture-r3b-20261216T080847Z")
    parser.add_argument("--r3a-dir", type=Path, default=root / "outputs/local_audit/architecture-r3a-20261216T055823Z")
    parser.add_argument("--skip-e-intermediates", action="store_true")
    args = parser.parse_args(argv)
    try:
        run_all(args.audit_dir, args.r3a_dir, compare_e=not args.skip_e_intermediates)
    except StrictComparisonError as exc:
        print(f"R3B_COMPARE_FAILED: {exc}", flush=True)
        return 1
    print("R3B_COMPARE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
