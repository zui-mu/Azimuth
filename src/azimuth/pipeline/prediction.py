"""Versioned prediction packages. A batch seal outside each package pins its receipt."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from azimuth.adapters.assets import resolve_project_context, resolve_project_target
from azimuth.human.pose import BodyPose
from azimuth.human.serialization import load_pose_archive, save_pose_archive
from azimuth.pipeline.run_lock import sha256_file

SCHEMA = "azimuth.prediction/1"
STAGES = ("initial", "final")
FRAME = "SMPL-X neutral beta=0; native axis-angle rad, native translation m; furniture XYZ m"
METHODS = ("unchanged", "vertical_clearance", "image_geometry_fit", "unresolved")


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf8")


def identity(data):
    return sha256(canonical(data)).hexdigest()


def write_once(path, data):
    payload = canonical(data) + b"\n"
    with path.open("xb") as stream:
        stream.write(payload)
    return sha256(payload).hexdigest()


def checked_json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Document checksum mismatch")
    result = json.loads(raw)
    if canonical(result) + b"\n" != raw:
        raise ValueError("Noncanonical document")
    return result


def task_path(root, folder, task):
    for key in ("task_id", "run_id", "case_id", "candidate_id"):
        if not re.fullmatch("[a-zA-Z0-9_-]+", task[key]) or Path(task[key]).is_reserved():
            raise ValueError("Invalid task identifier")
    for key in ("input_identity", "assets", "configuration", "source"):
        if not isinstance(task[key], dict) or not task[key]:
            raise ValueError("Incomplete prediction binding")
    ctx = resolve_project_context(root)
    path = resolve_project_target(ctx, Path(folder) / task["task_id"], label="prediction")
    parts = path.relative_to(ctx.project_root).parts
    if (len(parts) != 5 or parts[:2] not in (("outputs", "local_audit"), ("outputs", "runs"))
            or parts[2:4] != (task["run_id"], "predictions")):
        raise ValueError("Expected dedicated prediction directory")
    return path


def snapshot(q, t):
    """Own independent storage, including when tensors share the decoder's view."""
    out = BodyPose(q, t)
    out.pose.flags.writeable = out.translation.flags.writeable = False
    return out


def fingerprints(pose):
    return [sha256(x.tobytes()).hexdigest() for x in (pose.pose, pose.translation)]


def validate_evidence(data):
    if (data["method"] not in METHODS or type(data["image_observations"]) is not int
            or data["image_observations"] < 0):
        raise ValueError("Invalid refinement record")
    for k in ("image_error_px_before", "image_error_px_after", "joint_drift_mm"):
        if type(data[k]) not in (int, float) or not np.isfinite(data[k]):
            raise ValueError("Invalid refinement measurement")
    return data


def record(root, folder, task, predict):
    """Reserve a new directory before calling predict. Only a final receipt commits it."""
    dest = task_path(root, folder, task)
    dest.mkdir()
    header = dict(schema_version=SCHEMA, prediction_id=identity(task), task=task, coordinates=FRAME)
    try:
        initial, final, evidence = predict()
        files = {}
        for name, pose in zip(STAGES, (initial, final)):
            path = dest / (name + ".npz")
            save_pose_archive(path, pose.pose, pose.translation)
            raw = fingerprints(pose)
            if fingerprints(load_pose_archive(path)) != raw:
                raise ValueError("Lossy native round trip")
            files[name] = dict(sha256=sha256_file(path), native_sha256=raw)
        evidence = validate_evidence(evidence)
        unresolved = evidence["method"] == "unresolved"
        result = dict(**header, status="success", has_output=True, stages=files,
                      evidence=evidence, error=None, refinement_accepted=evidence["method"] in METHODS[1:3],
                      fallback_reason="no_admissible_clearance" if unresolved else None)
        canonical(result)
    except Exception as exc:
        result = dict(**header, status="failed", has_output=False, stages={},
                      error=f"{type(exc).__name__}: {exc}")
    return dict(status=result["status"], receipt_sha256=write_once(dest / "receipt.json", result))


def reload_prediction(root, folder, expected, seal):
    path = task_path(root, folder, expected)
    ctx = resolve_project_context(root)
    receipt = checked_json(resolve_project_target(ctx, path / "receipt.json", label="receipt"),
                           seal["receipt_sha256"])
    if (receipt["schema_version"] != SCHEMA or receipt["coordinates"] != FRAME
            or receipt["prediction_id"] != identity(expected) or canonical(receipt["task"]) != canonical(expected)
            or receipt["status"] != "success" or seal["status"] != "success"
            or receipt["has_output"] is not True or receipt["error"] is not None
            or set(receipt["stages"]) != set(STAGES)):
        raise ValueError("Incomplete or mismatched prediction")
    validate_evidence(receipt["evidence"])
    restored = {}
    for name in STAGES:
        member = receipt["stages"][name]
        arc = resolve_project_target(ctx, path / (name + ".npz"), label="stage")
        if sha256_file(arc) != member["sha256"]:
            raise ValueError("Stage checksum mismatch")
        pose = load_pose_archive(arc)
        if fingerprints(pose) != member["native_sha256"] or sha256_file(arc) != member["sha256"]:
            raise ValueError("Native stage changed")
        restored[name] = snapshot(pose.pose, pose.translation)
    return restored, receipt
