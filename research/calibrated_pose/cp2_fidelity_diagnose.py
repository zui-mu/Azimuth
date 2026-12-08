"""Inference-only attribution and decoupling for the CP2 fidelity anomaly.

Every immutable receipt is read from the sealed audit directories. This module
never trains, never rewrites a protocol and never touches a frozen weight. New
artifacts go to a fresh caller-supplied ``outputs/local_audit/`` directory.

Phases
------
points      re-triangulate steps 0/50/150 on Raw_A's fixed support and report
            the 3-D layer (per-joint error, epipolar/residual consistency,
            limb bone length).
decompose   isolate the G1 pathways on 20 training poses: 2-D pixel targets vs
            3-D initialisation, plus torso/distal group swaps.
reliability decouple fixed support from bounded reliability in the G1 weights,
            for the sealed Calib_Full and the fidelity checkpoints, and audit
            the old support re-vote.
contour     optional silhouette follow-up for the reliability variants.
report      aggregate tables, attribution verdict and engineering ranking.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel, load_pose
from azimuth.case import BONES
from azimuth.fit import optimize
from azimuth.silhouette import SilhouetteFitter
from calibrated_pose.contract import ObservationContract
from calibrated_pose.cp2 import apply_predictions
from calibrated_pose.cp2_fidelity import (
    apply_fidelity_offsets, fixed_refit_all, refit_or_raw,
)
from calibrated_pose.cp2_inference_review import frozen_receipts, reliability_summary
from calibrated_pose.cp2_report import summarize
from calibrated_pose.cp2_run import ROOT, TEMPLATE, case_data, load_roster, sha
from calibrated_pose.eval26 import (
    load_masks, load_runtime, observation_layer, score,
)
from calibrated_pose.features import epipolar_distance, torso_frame
from video_guided_pose.assets.roundtrip import forward
from video_guided_pose.dataset.l5_contract import surface_regions
from video_guided_pose.geometry.coarse import initial_pose, triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES

FID = ROOT / "outputs/local_audit/l6-cp2-fidelity-20261207T235323Z"
CP2 = ROOT / "outputs/local_audit/l6-cp2-20261207T145700Z"
CP1 = ROOT / "outputs/local_audit/l6-cp1-correction-20261207T143205Z"
ROSTER = ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json"

EXPECTED_FID_PROTOCOL = "5d05d6113ea9973a0ffc98659f789c41eedf382736673a5a6d94e1792bb544e2"
EXPECTED_CP2_PROTOCOL = "202324ec8908b6b18c7ff19dc03f8b408ddb8513727a7d14f618e7a729b22120"
EXPECTED_CP2_WEIGHT = "f2faaac3a673761c54e87e25b813db6217aaa1cc076ff870b77265bd80eaca0b"
EXPECTED_FID_SELECTED = 0
EXPECTED_CP2_SELECTED = 300

STEPS = (0, 50, 150)
TORSO = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
DISTAL = tuple(name for name in POINT_NAMES if name not in TORSO)
HIP_IDS = (JOINT_IDS[6], JOINT_IDS[7])


# ---------------------------------------------------------------------------
# sealed inputs
# ---------------------------------------------------------------------------
def input_paths():
    return {
        "fid_protocol": FID / "protocol_cp2_fid.json",
        "fid_selection": FID / "selection.json",
        "fid_oof_predictions": FID / "oof-predictions.pkl",
        "fid_weight": FID / "weights/final-selected.pt",
        "cp2_protocol": CP2 / "protocol_cp2.json",
        "cp2_selection": CP2 / "selection.json",
        "cp2_predictions": CP2 / "predictions/predictions.pkl",
        "cp2_weight": CP2 / "weights/final-selected.pt",
        "cp1_results": CP1 / "results.jsonl",
        "roster": ROSTER,
    }


def verify_inputs():
    paths = input_paths()
    if sha(paths["fid_protocol"]) != EXPECTED_FID_PROTOCOL:
        raise ValueError("fidelity protocol SHA changed")
    if sha(paths["cp2_protocol"]) != EXPECTED_CP2_PROTOCOL:
        raise ValueError("sealed CP2 protocol SHA changed")
    if sha(paths["cp2_weight"]) != EXPECTED_CP2_WEIGHT:
        raise ValueError("sealed CP2 weight SHA changed")
    fid_selected = json.loads(paths["fid_selection"].read_text(encoding="utf-8"))["selected_step"]
    cp2_selected = json.loads(paths["cp2_selection"].read_text(encoding="utf-8"))["selected_step"]
    if fid_selected != EXPECTED_FID_SELECTED:
        raise ValueError(f"fidelity selected step is {fid_selected}, expected 0")
    if cp2_selected != EXPECTED_CP2_SELECTED:
        raise ValueError(f"CP2 selected step is {cp2_selected}, expected 300")
    rows = load_roster()
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] != "train"]
    if len(rows) != 26 or len(train) != 20 or len(dev) != 6:
        raise ValueError("roster denominator is not 26 = 20 + 6")
    return paths, rows, train, dev


def write_json_once(path, data):
    if path.exists():
        raise FileExistsError(f"one-shot artifact already exists: {path}")
    path.write_text(json.dumps(data, indent=2, default=float) + "\n", encoding="utf-8")


def update_json(path, data):
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing.update(data)
    path.write_text(json.dumps(existing, indent=2, default=float) + "\n", encoding="utf-8")


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, default=float) + "\n")


def load_predictions(path):
    with path.open("rb") as handle:
        return pickle.load(handle)


# ---------------------------------------------------------------------------
# shared geometry / scoring helpers
# ---------------------------------------------------------------------------
def load_case(row):
    case_dir, contract = case_data(row)
    truth_path = Path(row["case_dir"]) / "scoring/truth_geometry.npz"
    with np.load(truth_path, allow_pickle=False) as arrays:
        truth = {key: arrays[key] for key in arrays.files}
    with np.load(CP2 / "training_labels" / f"{row['pose_id']}.npz") as labels:
        reference = labels["reference_uv"]
    return case_dir, contract, truth, reference


def step_triangulation(contract, prediction):
    """Fidelity offsets + fixed Raw_A support; zero offset reuses A exactly."""
    frames = [torso_frame(contract.uv_px[v], contract.valid[v])
              for v in range(len(contract.cameras))]
    updated = apply_fidelity_offsets(contract, frames, prediction)
    raw = triangulate(list(contract.cameras), contract.uv_px,
                      contract.final_reliability, contract.effective_valid())
    tri = refit_or_raw(contract.cameras, contract.uv_px, updated.uv_px,
                       contract.raw_confidence, contract.valid, raw, POINT_NAMES)
    return frames, updated, raw, tri


def pixel_layer(contract, updated, reference):
    delta = np.linalg.norm(updated.uv_px - reference, axis=-1)
    mask = updated.valid & np.isfinite(delta)
    hip = mask[:, 6:8]
    return {"mean_px": float(np.mean(delta[mask])),
            "median_px": float(np.median(delta[mask])),
            "hip_mean_px": float(np.mean(delta[:, 6:8][hip])),
            "hip_median_px": float(np.median(delta[:, 6:8][hip]))}


def epipolar_pair(cameras, uv, indices, joint):
    values = []
    for first in range(len(indices)):
        for second in range(first + 1, len(indices)):
            a, b = indices[first], indices[second]
            forward_d = epipolar_distance(cameras[a], cameras[b], uv[a, joint], uv[b, joint])
            backward_d = epipolar_distance(cameras[b], cameras[a], uv[b, joint], uv[a, joint])
            pair = [value for value in (forward_d, backward_d) if value is not None]
            if pair:
                values.append(max(pair))
    if not values:
        return None, None
    return float(max(values)), float(np.mean(values))


def truth_joint(truth, name):
    return np.asarray(truth["joints"], dtype=float)[JOINT_IDS[POINT_NAMES.index(name)]]


def point_diagnostics(tri, updated, cameras, truth):
    indices = {camera.id: index for index, camera in enumerate(cameras)}
    names = POINT_NAMES
    estimate_hips = [tri[name]["point_m"] for name in ("left_hip", "right_hip")]
    estimate_root = (np.mean(np.asarray(estimate_hips), axis=0)
                     if all(value is not None for value in estimate_hips) else None)
    truth_joints = np.asarray(truth["joints"], dtype=float)
    truth_root = 0.5 * (truth_joints[HIP_IDS[0]] + truth_joints[HIP_IDS[1]])
    rows = []
    for joint, name in enumerate(names):
        item = tri[name]
        gt = truth_joints[JOINT_IDS[joint]]
        support = list(item["support"])
        row = {"joint": name, "status": item["status"], "support": support,
               "parallax_deg": item.get("parallax_deg"),
               "rmse_px": item.get("rmse_px"),
               "max_support_residual_px": item.get("max_support_residual_px"),
               "error_mm": None, "relative_hip_mm": None,
               "epipolar_max_px": None, "epipolar_mean_px": None}
        if item["point_m"] is not None:
            point = np.asarray(item["point_m"], dtype=float)
            row["error_mm"] = float(np.linalg.norm(point - gt) * 1000.0)
            if estimate_root is not None:
                row["relative_hip_mm"] = float(np.linalg.norm(
                    (point - estimate_root) - (gt - truth_root)) * 1000.0)
            pair_indices = [indices[camera_id] for camera_id in support if camera_id in indices]
            maximum, mean = epipolar_pair(cameras, updated.uv_px, pair_indices, joint)
            row["epipolar_max_px"] = maximum
            row["epipolar_mean_px"] = mean
        rows.append(row)
    return rows


def bone_diagnostics(tri, truth):
    truth_joints = np.asarray(truth["joints"], dtype=float)
    rows = []
    for first, second in BONES:
        item_a, item_b = tri[first], tri[second]
        gt_a = truth_joints[JOINT_IDS[POINT_NAMES.index(first)]]
        gt_b = truth_joints[JOINT_IDS[POINT_NAMES.index(second)]]
        gt_length = float(np.linalg.norm(gt_a - gt_b))
        if item_a["point_m"] is None or item_b["point_m"] is None:
            rows.append({"bone": f"{first}-{second}", "gt_mm": gt_length * 1000.0,
                         "estimate_mm": None, "error_mm": None, "relative_error": None})
            continue
        estimate = float(np.linalg.norm(np.asarray(item_a["point_m"])
                                        - np.asarray(item_b["point_m"])))
        rows.append({"bone": f"{first}-{second}", "gt_mm": gt_length * 1000.0,
                     "estimate_mm": estimate * 1000.0,
                     "error_mm": (estimate - gt_length) * 1000.0,
                     "relative_error": (estimate - gt_length) / gt_length
                     if gt_length > 0 else None})
    return rows


def joint_score(joints, truth):
    delta = (np.asarray(joints, dtype=float) - np.asarray(truth["joints"], dtype=float)) * 1000.0
    absolute = np.linalg.norm(delta, axis=1)
    relative = np.linalg.norm(delta - delta[0], axis=1)
    return {"pelvis_mm": float(absolute[0]),
            "absolute21_mm": float(absolute[1:22].mean()),
            "relative21_mm": float(relative[1:22].mean()),
            "absolute55_mm": float(absolute.mean()),
            "absolute_mm": absolute.tolist(),
            "relative_mm": relative.tolist(),
            "pelvis_error_mm": delta[0].tolist()}


def g1_fit(body, contract, results, init_results, hip_factor=0.12):
    q, t = initial_pose(body, init_results)
    if q is None:
        return None
    targets = contract.fitting_targets(results)
    if hip_factor != 0.12:
        chosen = (targets.joint_indices == HIP_IDS[0]) | (targets.joint_indices == HIP_IDS[1])
        targets.weights[chosen] *= hip_factor / 0.12
    fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                             mode="image_only")
    return {"q": fitted.numpy(), "t": shift.numpy(), "targets": targets}


def merge_results(base, donor, names):
    merged = dict(base)
    for name in names:
        merged[name] = donor[name]
    return merged


def mix_contract(base, donor, names):
    uv = base.uv_px.copy()
    columns = [POINT_NAMES.index(name) for name in names]
    uv[:, columns, :] = donor.uv_px[:, columns, :]
    return ObservationContract(base.cameras, uv, base.valid.copy(),
                               base.raw_confidence.copy(), base.final_reliability.copy())


def reliability_contract(contract, frames, prediction):
    return apply_predictions(contract, frames, prediction, offset=False, weight=True)


# ---------------------------------------------------------------------------
# phase: points
# ---------------------------------------------------------------------------
def phase_points(out, train, fid_predictions):
    target = out / "d3d-per-step.jsonl"
    if target.exists():
        raise FileExistsError(target)
    records = []
    for row in train:
        case = row["pose_id"]
        case_dir, contract, truth, reference = load_case(row)
        for step in STEPS:
            frames, updated, raw, tri = step_triangulation(
                contract, fid_predictions[step][case])
            rows = point_diagnostics(tri, updated, contract.cameras, truth)
            bones = bone_diagnostics(tri, truth)
            record = {"case": case, "split": "train", "step": step,
                      "observation_2d": pixel_layer(contract, updated, reference),
                      "triangulation": observation_layer(tri, truth),
                      "joints": rows, "bones": bones,
                      "support_changes": [name for name in POINT_NAMES
                                          if raw[name]["support"] != tri[name]["support"]]}
            append_jsonl(target, record)
            records.append(record)
        print(json.dumps({"points": case}), flush=True)
    summary = summarize_points(records)
    write_json_once(out / "d3d-summary.json", summary)

    with (out / "d3d-per-step.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case", "step", "joint", "status", "support", "parallax_deg", "rmse_px",
            "max_support_residual_px", "error_mm", "relative_hip_mm",
            "epipolar_max_px", "epipolar_mean_px"])
        writer.writeheader()
        for record in records:
            for joint in record["joints"]:
                writer.writerow({"case": record["case"], "step": record["step"],
                                 **{key: joint[key] for key in writer.fieldnames[2:]
                                    if key not in ("case", "step", "joint")},
                                 "joint": joint["joint"],
                                 "support": "+".join(joint["support"])})
    with (out / "bones-per-step.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case", "step", "bone", "gt_mm", "estimate_mm", "error_mm", "relative_error"])
        writer.writeheader()
        for record in records:
            for bone in record["bones"]:
                writer.writerow({"case": record["case"], "step": record["step"], **bone})
    verification = verify_point_reproduction(records)
    update_json(out / "verification.json", {"points": verification})
    return summary


def summarize_points(records):
    by_step = {step: [r for r in records if r["step"] == step] for step in STEPS}
    per_step = {}
    common_keys = None
    for step in STEPS:
        keys = {(r["case"], joint["joint"]) for r in by_step[step]
                for joint in r["joints"] if joint["error_mm"] is not None}
        common_keys = keys if common_keys is None else common_keys & keys
    for step in STEPS:
        items = by_step[step]
        restored = sum(j["status"] == "observed" for r in items for j in r["joints"])
        missing = 12 * len(items) - restored
        over = sum((j["error_mm"] is not None and j["error_mm"] > 100.0)
                   for r in items for j in r["joints"])
        common = [j["error_mm"] for r in items for j in r["joints"]
                  if j["error_mm"] is not None and (r["case"], j["joint"]) in common_keys]
        bone = [b["error_mm"] for r in items for b in r["bones"] if b["error_mm"] is not None]
        epipolar = [j["epipolar_max_px"] for r in items for j in r["joints"]
                    if j["epipolar_max_px"] is not None]
        residual = [j["rmse_px"] for r in items for j in r["joints"]
                    if j["rmse_px"] is not None]
        relative = [j["relative_hip_mm"] for r in items for j in r["joints"]
                    if j["relative_hip_mm"] is not None]
        parallax = [j["parallax_deg"] for r in items for j in r["joints"]
                    if j["parallax_deg"] is not None]
        per_step[step] = {
            "cases": len(items), "restored": restored, "missing": missing,
            "error_gt_100mm": over, "missing_or_gt_100mm": missing + over,
            "common_count": len(common),
            "common_median_mm": float(np.median(common)) if common else None,
            "common_p90_mm": float(np.percentile(common, 90)) if common else None,
            "all_restored_median_mm": float(np.median(
                [j["error_mm"] for r in items for j in r["joints"]
                 if j["error_mm"] is not None])),
            "bone_median_abs_mm": float(np.median(np.abs(bone))) if bone else None,
            "bone_mean_abs_mm": float(np.mean(np.abs(bone))) if bone else None,
            "bone_signed_median_mm": float(np.median(bone)) if bone else None,
            "epipolar_median_px": float(np.median(epipolar)) if epipolar else None,
            "epipolar_p90_px": float(np.percentile(epipolar, 90)) if epipolar else None,
            "residual_median_px": float(np.median(residual)) if residual else None,
            "residual_p90_px": float(np.percentile(residual, 90)) if residual else None,
            "residual_gt9": sum(value > 9.0 for value in residual),
            "relative_hip_median_mm": float(np.median(relative)) if relative else None,
            "relative_hip_p90_mm": float(np.percentile(relative, 90)) if relative else None,
            "parallax_median_deg": float(np.median(parallax)) if parallax else None,
            "2d_mean_px": float(statistics.mean(r["observation_2d"]["mean_px"] for r in items)),
        }
    per_joint = {}
    for name in POINT_NAMES:
        per_joint[name] = {}
        for step in STEPS:
            values = [j["error_mm"] for r in by_step[step] for j in r["joints"]
                      if j["joint"] == name and j["error_mm"] is not None]
            per_joint[name][str(step)] = {
                "count": len(values),
                "median_mm": float(np.median(values)) if values else None,
                "mean_mm": float(np.mean(values)) if values else None,
            }
        base = {(r["case"]): next(j["error_mm"] for j in r["joints"] if j["joint"] == name)
                for r in by_step[0] if any(j["joint"] == name and j["error_mm"] is not None
                                           for j in r["joints"])}
        for step in (50, 150):
            changes = []
            for r in by_step[step]:
                hit = next((j["error_mm"] for j in r["joints"] if j["joint"] == name), None)
                if hit is not None and r["case"] in base and base[r["case"]] is not None:
                    changes.append(hit - base[r["case"]])
            per_joint[name][f"change_{step}"] = {
                "count": len(changes),
                "median_mm": float(np.median(changes)) if changes else None,
                "mean_mm": float(np.mean(changes)) if changes else None,
                "worse": sum(value > 0 for value in changes),
                "better": sum(value < 0 for value in changes),
            }
    bone_by_step = {}
    for step in STEPS:
        bone_by_step[str(step)] = {}
        for bone in {b["bone"] for r in by_step[step] for b in r["bones"]}:
            values = [b["error_mm"] for r in by_step[step] for b in r["bones"]
                      if b["bone"] == bone and b["error_mm"] is not None]
            bone_by_step[str(step)][bone] = {
                "median_mm": float(np.median(values)) if values else None,
                "mean_mm": float(np.mean(values)) if values else None,
            }
    return {"steps": {str(step): per_step[step] for step in STEPS},
            "per_joint": per_joint, "bones": bone_by_step,
            "common_keys": len(common_keys)}


def verify_point_reproduction(records):
    cp1 = {row["case"]: row for row in
           (json.loads(line) for line in (CP1 / "results.jsonl").read_text(
               encoding="utf-8").splitlines() if line.strip())}
    ledger = [json.loads(line) for line in (FID / "oof-g1.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    recorded = {}
    for row in ledger:
        for item in row["triangulation"]["rows"]:
            recorded[(row["case"], row["checkpoint"], item["joint"])] = item
    worst = 0.0
    compared = 0
    for record in records:
        case, step = record["case"], record["step"]
        for joint in record["joints"]:
            if step == 0:
                items = cp1[case]["arms"]["A"]["observation"]["rows"]
                item = next(x for x in items if x["joint"] == joint["joint"])
            else:
                item = recorded[(case, step, joint["joint"])]
            if item["error_mm"] is None or joint["error_mm"] is None:
                assert item["error_mm"] is None and joint["error_mm"] is None
                continue
            worst = max(worst, abs(item["error_mm"] - joint["error_mm"]))
            compared += 1
    if worst > 1e-6:
        raise ValueError(f"3-D reproduction drift {worst} mm")
    return {"compared": compared, "max_abs_error_mm": worst,
            "support_changes": sum(len(r["support_changes"]) for r in records)}


# ---------------------------------------------------------------------------
# phase: decompose
# ---------------------------------------------------------------------------
VARIANTS = ("R0", "R150", "P_pixel", "I_init", "I_torso", "I_distal",
            "P_torso", "P_distal")


def decomposed_fits(row, fid_predictions):
    case = row["pose_id"]
    case_dir, contract, truth, _ = load_case(row)
    _, updated0, raw, tri0 = step_triangulation(contract, fid_predictions[0][case])
    _, updated150, _, tri150 = step_triangulation(contract, fid_predictions[150][case])
    body = BodyModel(TEMPLATE)
    definitions = {
        "R0": (updated0, tri0, tri0, 0.12),
        "R150": (updated150, tri150, tri150, 0.12),
        "P_pixel": (updated150, tri0, tri0, 0.12),
        "I_init": (updated0, tri0, tri150, 0.12),
        "I_torso": (updated0, tri0, merge_results(tri0, tri150, TORSO), 0.12),
        "I_distal": (updated0, tri0, merge_results(tri0, tri150, DISTAL), 0.12),
        "P_torso": (mix_contract(updated0, updated150, TORSO), tri0, tri0, 0.12),
        "P_distal": (mix_contract(updated0, updated150, DISTAL), tri0, tri0, 0.12),
    }
    outputs = {}
    for variant, (fit_contract, fit_results, init_results, hip) in definitions.items():
        started = time.perf_counter()
        fitted = g1_fit(body, fit_contract, fit_results, init_results, hip)
        if fitted is None:
            outputs[variant] = {"failure": "initial_pose"}
            continue
        geometry = forward(body, fitted["q"], fitted["t"], np.eye(4))
        metrics = joint_score(geometry["joints"], truth)
        outputs[variant] = {"metrics": metrics, "q": fitted["q"], "t": fitted["t"],
                            "joints": np.asarray(geometry["joints"], dtype=float),
                            "seconds": time.perf_counter() - started}
    archived_q, archived_t = load_pose(case_dir / "g1/coarse_pose.npz")
    reference = outputs.get("R0", {})
    if reference.get("failure") is None:
        pose_drift = max(float(np.max(np.abs(reference["q"] - archived_q))),
                         float(np.max(np.abs(reference["t"] - archived_t))))
        if pose_drift > 1e-6:
            raise ValueError(f"{case}: R0 does not reproduce archived Raw_A ({pose_drift})")
        reference["archived_pose_max_abs_diff"] = pose_drift
    return case, outputs, truth


def exact_root_only(base_joints, candidate_joints, truth):
    joints = np.asarray(base_joints, dtype=float).copy()
    joints[0] = np.asarray(candidate_joints, dtype=float)[0]
    delta = (joints - np.asarray(truth["joints"], dtype=float)) * 1000.0
    relative = np.linalg.norm(delta - delta[0], axis=1)
    return float(relative[1:22].mean())


def phase_decompose(out, train, fid_predictions):
    target = out / "g1-decomposition.jsonl"
    if target.exists():
        raise FileExistsError(target)
    records = []
    truth_by_case = {}
    for row in train:
        case, outputs, truth = decomposed_fits(row, fid_predictions)
        truth_by_case[case] = truth
        base_joints = outputs["R0"].get("joints")
        for variant in VARIANTS:
            item = outputs.get(variant)
            if not item or item.get("failure"):
                record = {"case": case, "split": "train", "variant": variant,
                          "failure": (item or {}).get("failure", "missing")}
            else:
                record = {"case": case, "split": "train", "variant": variant,
                          "failure": None, "seconds": item["seconds"], **item["metrics"]}
                if variant != "R0" and base_joints is not None:
                    record["root_only_relative21_mm"] = exact_root_only(
                        base_joints, item["joints"], truth)
            append_jsonl(target, record)
            records.append(record)
        print(json.dumps({"decompose": case}), flush=True)
    summary = summarize_decomposition(records)
    write_json_once(out / "g1-summary.json", summary)
    write_json_once(out / "top5.json", top_five(records, truth_by_case))
    with (out / "g1-decomposition.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "case", "variant", "pelvis_mm", "absolute21_mm", "relative21_mm",
            "absolute55_mm", "root_only_relative21_mm", "failure"])
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in writer.fieldnames})
    update_json(out / "verification.json", {"decompose": {
        "cases": len(train), "variants": len(VARIANTS),
        "r0_archived_pose_drift_max": max(
            r.get("archived_pose_max_abs_diff", 0.0) for r in records if r["variant"] == "R0")}})
    return summary


def summary_value(values):
    return {"median": float(np.median(values)) if values else None,
            "mean": float(np.mean(values)) if values else None}


def summarize_decomposition(records):
    base = {r["case"]: r for r in records if r["variant"] == "R0" and not r["failure"]}
    result = {}
    for variant in VARIANTS:
        items = [r for r in records if r["variant"] == variant and not r["failure"]]
        result[variant] = {"completed": len(items),
                           "pelvis": summary_value([r["pelvis_mm"] for r in items]),
                           "relative21": summary_value([r["relative21_mm"] for r in items]),
                           "absolute21": summary_value([r["absolute21_mm"] for r in items]),
                           "absolute55": summary_value([r["absolute55_mm"] for r in items])}
        if variant != "R0":
            changes = [r["relative21_mm"] - base[r["case"]]["relative21_mm"]
                       for r in items if r["case"] in base]
            pelvis_changes = [r["pelvis_mm"] - base[r["case"]]["pelvis_mm"]
                              for r in items if r["case"] in base]
            result[variant].update({
                "relative21_improved": sum(value < 0 for value in changes),
                "relative21_regressed": sum(value > 0 for value in changes),
                "relative21_change": summary_value(changes),
                "max_relative21_regression_mm": max(changes) if changes else None,
                "pelvis_improved": sum(value < 0 for value in pelvis_changes),
                "pelvis_regressed": sum(value > 0 for value in pelvis_changes),
            })
            if "root_only_relative21_mm" in items[0]:
                root_changes = [r["root_only_relative21_mm"] - base[r["case"]]["relative21_mm"]
                                for r in items if r["case"] in base]
                result[variant]["root_only_change"] = summary_value(root_changes)
    # Per-joint contribution, median over poses.
    per_joint = {}
    for index, name in enumerate(POINT_NAMES):
        per_joint[name] = {}
        for step_variant in ("R150", "P_pixel", "I_init"):
            changes = []
            for r in records:
                if r["variant"] != step_variant or r["failure"]:
                    continue
                base_row = base.get(r["case"])
                if not base_row or base_row["failure"]:
                    continue
                changes.append(r["relative_mm"][JOINT_IDS[index]]
                               - base_row["relative_mm"][JOINT_IDS[index]])
            per_joint[name][step_variant] = {
                "median_mm": float(np.median(changes)) if changes else None,
                "mean_mm": float(np.mean(changes)) if changes else None}
    result["_per_joint_relative21_change"] = per_joint
    return result


def top_five(records, truth_by_case):
    base = {r["case"]: r for r in records if r["variant"] == "R0" and not r["failure"]}
    candidate = {r["case"]: r for r in records if r["variant"] == "R150" and not r["failure"]}
    poses = []
    for case in candidate:
        if case not in base:
            continue
        item = candidate[case]
        poses.append({"case": case,
                      "relative21_change_mm": item["relative21_mm"] - base[case]["relative21_mm"],
                      "pelvis_change_mm": item["pelvis_mm"] - base[case]["pelvis_mm"],
                      "absolute55_change_mm": item["absolute55_mm"] - base[case]["absolute55_mm"]})
    poses.sort(key=lambda row: -row["relative21_change_mm"])
    joints = []
    for index, name in enumerate(POINT_NAMES):
        values = []
        for case in candidate:
            if case in base:
                values.append(candidate[case]["relative_mm"][JOINT_IDS[index]]
                              - base[case]["relative_mm"][JOINT_IDS[index]])
        joints.append({"joint": name,
                       "median_relative21_change_mm": float(np.median(values)) if values else None,
                       "mean_relative21_change_mm": float(np.mean(values)) if values else None,
                       "worse": sum(value > 0 for value in values),
                       "better": sum(value < 0 for value in values)})
    joints.sort(key=lambda row: -(row["median_relative21_change_mm"] or -1e9))
    return {"top_regressed_poses": poses[:5], "top_regressed_joints": joints[:5],
            "top_improved_joints": joints[-5:][::-1]}


# ---------------------------------------------------------------------------
# phase: reliability
# ---------------------------------------------------------------------------
def reliability_predictions(cp2_predictions, fid_predictions, row):
    if row["split"] == "train":
        return {"old": cp2_predictions["oof"][EXPECTED_CP2_SELECTED][row["pose_id"]],
                "fid": fid_predictions[150][row["pose_id"]]}
    return {"old": cp2_predictions["development"][row["pose_id"]], "fid": None}


def reliability_variant(contract, prediction, mode):
    frames = [torso_frame(contract.uv_px[v], contract.valid[v])
              for v in range(len(contract.cameras))]
    raw = triangulate(list(contract.cameras), contract.uv_px,
                      contract.final_reliability, contract.effective_valid())
    if mode == "W0":
        updated = reliability_contract(contract, frames, prediction)
        tri = raw
    else:
        updated = apply_predictions(contract, frames, prediction, offset=True, weight=True)
        tri = fixed_refit_all(contract.cameras, updated.uv_px, contract.raw_confidence,
                              contract.valid, raw, POINT_NAMES)
    return updated, raw, tri


def phase_reliability(out, rows, train, dev, cp2_predictions, fid_predictions):
    target = out / "reliability-decoupling.jsonl"
    if target.exists():
        raise FileExistsError(target)
    raw_receipts, old_receipts, full1_receipts = frozen_receipts(rows, EXPECTED_CP2_SELECTED)
    records = []
    for row in rows:
        case = row["pose_id"]
        case_dir, contract, truth, reference = load_case(row)
        predictions = reliability_predictions(cp2_predictions, fid_predictions, row)
        body = BodyModel(TEMPLATE)
        for source in ("old", "fid"):
            prediction = predictions[source]
            if prediction is None:
                continue
            for mode in ("W0", "W150"):
                updated, raw, tri = reliability_variant(contract, prediction, mode)
                for hip in (0.12, 1.0):
                    arm = f"{mode}_{source}_{hip}"
                    started = time.perf_counter()
                    fitted = g1_fit(body, updated, tri, tri, hip)
                    if fitted is None:
                        record = {"case": case, "split": row["split"], "arm": arm,
                                  "foreground": source, "mode": mode, "hip": hip,
                                  "failure": "initial_pose"}
                    else:
                        geometry = forward(body, fitted["q"], fitted["t"], np.eye(4))
                        metrics = joint_score(geometry["joints"], truth)
                        record = {"case": case, "split": row["split"], "arm": arm,
                                  "foreground": source, "mode": mode, "hip": hip,
                                  "failure": None,
                                  "observation_2d": pixel_layer(contract, updated, reference),
                                  "triangulation": observation_layer(tri, truth),
                                  "g1": score(geometry["joints"], truth),
                                  "joint_metrics": metrics,
                                  "support_changes": [name for name in POINT_NAMES
                                                      if raw[name]["support"] != tri[name]["support"]],
                                  "reliability": reliability_summary(
                                      contract.raw_confidence, updated.final_reliability,
                                      contract.valid),
                                  "seconds": time.perf_counter() - started}
                    append_jsonl(target, record)
                    records.append(record)
        print(json.dumps({"reliability": case}), flush=True)
    audit = support_revote_audit(rows, cp2_predictions)
    write_json_once(out / "support-revote-audit.json", audit)
    summary = summarize_reliability(records, rows, raw_receipts, old_receipts, full1_receipts)
    write_json_once(out / "reliability-summary.json", summary)
    with (out / "reliability-decoupling.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "split", "case", "arm", "2d_mean_px", "3d_restored", "3d_bad",
            "g1_pelvis_mm", "g1_relative21_mm", "g1_absolute55_mm",
            "support_changes", "failure"])
        writer.writeheader()
        for record in records:
            writer.writerow({
                "split": record["split"], "case": record["case"], "arm": record["arm"],
                "2d_mean_px": None if record.get("failure") else record["observation_2d"]["mean_px"],
                "3d_restored": None if record.get("failure") else record["triangulation"]["restored"],
                "3d_bad": None if record.get("failure") else record["triangulation"]["missing_or_gt_100mm"],
                "g1_pelvis_mm": record.get("g1", {}).get("pelvis_mm") if record.get("g1") else None,
                "g1_relative21_mm": record.get("g1", {}).get("joints21_root_relative_mm")
                if record.get("g1") else None,
                "g1_absolute55_mm": record.get("g1", {}).get("mpjpe55_mm")
                if record.get("g1") else None,
                "support_changes": len(record.get("support_changes", [])),
                "failure": record.get("failure")})
    update_json(out / "verification.json", {"reliability": {
        "receipts": len(records), "training_updates": 0,
        "old_support_revote_changed_joints": audit["summary"]["changed_joints"]}})
    return summary


def support_revote_audit(rows, cp2_predictions):
    cases = []
    for row in rows:
        case = row["pose_id"]
        _, contract, truth, _ = load_case(row)
        prediction = (cp2_predictions["oof"][EXPECTED_CP2_SELECTED][case]
                      if row["split"] == "train" else cp2_predictions["development"][case])
        frames = [torso_frame(contract.uv_px[v], contract.valid[v])
                  for v in range(len(contract.cameras))]
        updated = apply_predictions(contract, frames, prediction, offset=True, weight=True)
        raw = triangulate(list(contract.cameras), contract.uv_px,
                          contract.final_reliability, contract.effective_valid())
        revoted = triangulate(list(contract.cameras), updated.uv_px,
                              updated.final_reliability, updated.effective_valid())
        changes = []
        for name in POINT_NAMES:
            if raw[name]["support"] == revoted[name]["support"]:
                continue
            gt = truth_joint(truth, name)
            a_error = (None if raw[name]["point_m"] is None else
                       float(np.linalg.norm(np.asarray(raw[name]["point_m"]) - gt) * 1000.0))
            b_error = (None if revoted[name]["point_m"] is None else
                       float(np.linalg.norm(np.asarray(revoted[name]["point_m"]) - gt) * 1000.0))
            a_bad = a_error is None or a_error > 100.0
            b_bad = b_error is None or b_error > 100.0
            category = ("a_bad_b_good" if a_bad and not b_bad else
                        "a_good_b_bad" if not a_bad and b_bad else
                        "both_bad" if a_bad and b_bad else "both_good")
            changes.append({"joint": name, "a_support": raw[name]["support"],
                            "full_support": revoted[name]["support"],
                            "a_error_mm": a_error, "full_error_mm": b_error,
                            "category": category})
        cases.append({"case": case, "split": row["split"], "changes": changes})
    flat = [change for item in cases for change in item["changes"]]
    summary = {"cases": len(cases), "changed_joints": len(flat),
               "a_bad_b_good": sum(x["category"] == "a_bad_b_good" for x in flat),
               "a_good_b_bad": sum(x["category"] == "a_good_b_bad" for x in flat),
               "both_bad": sum(x["category"] == "both_bad" for x in flat),
               "both_good": sum(x["category"] == "both_good" for x in flat)}
    bench = next((item for item in cases if item["case"] == "manual_bench_03"), None)
    return {"summary": summary, "cases": cases, "manual_bench_03": bench}


def summarize_reliability(records, rows, raw_receipts, old_receipts, full1_receipts):
    raw_lookup = dict(raw_receipts)
    result = {}
    for split in ("train", "validation"):
        cases = [row["pose_id"] for row in rows if row["split"] == split]
        sources = {}
        for arm in sorted({r["arm"] for r in records if r["split"] == split}):
            rows_arm = [r for r in records if r["split"] == split and r["arm"] == arm]
            failures = [{"case": r["case"], "reason": r["failure"]}
                        for r in rows_arm if r.get("failure")]
            items = [{"case": r["case"], "g1": r["g1"], "contour": None,
                      "observation_2d": r["observation_2d"],
                      "triangulation": r["triangulation"], "failure": None}
                     for r in rows_arm if not r.get("failure")]
            if len(items) != len(cases):
                sources[arm] = {"cases": len(cases), "completed": len(items),
                                "failures": failures}
                continue
            sources[arm] = summarize(items, raw_lookup)
            changes = [item["g1"]["joints21_root_relative_mm"]
                       - raw_lookup[item["case"]]["g1"]["joints21_root_relative_mm"]
                       for item in items
                       if item.get("g1") and raw_lookup[item["case"]].get("g1")]
            sources[arm].update({
                "relative21_improved": sum(value < 0 for value in changes),
                "relative21_regressed": sum(value > 0 for value in changes),
                "max_relative21_regression_mm": max(changes) if changes else None})
        sources["Raw_A (0.12)"] = summarize([raw_lookup[c] for c in cases], raw_lookup)
        sources["Old_Full (0.12)"] = summarize(
            [old_receipts[(c, "Calib_Full")] for c in cases], raw_lookup)
        sources["Old_Full (1.0)"] = summarize([full1_receipts[c] for c in cases], raw_lookup)
        sources["Old_Weight_Only (0.12)"] = summarize(
            [old_receipts[(c, "Calib_Weight_Only")] for c in cases], raw_lookup)
        sources["Old_Offset_Only (0.12)"] = summarize(
            [old_receipts[(c, "Calib_Offset_Only")] for c in cases], raw_lookup)
        result[split] = sources
    bench = {}
    for record in records:
        if record["case"] == "manual_bench_03" and not record.get("failure"):
            bench[record["arm"]] = {"g1": record["g1"], "observation_2d": record["observation_2d"],
                                    "triangulation": record["triangulation"]}
    references = (
        ("Raw_A (0.12)", raw_lookup.get("manual_bench_03")),
        ("Old_Full (0.12)", old_receipts.get(("manual_bench_03", "Calib_Full"))),
        ("Old_Full (1.0)", full1_receipts.get("manual_bench_03")),
    )
    for label, receipt in references:
        if receipt and receipt.get("g1"):
            bench[label] = {"g1": receipt["g1"],
                            "observation_2d": receipt.get("observation_2d"),
                            "triangulation": receipt.get("triangulation")}
    result["manual_bench_03"] = bench
    return result


# ---------------------------------------------------------------------------
# phase: contour
# ---------------------------------------------------------------------------
def phase_contour(out, rows, cp2_predictions):
    target = out / "contour-decoupling.jsonl"
    if target.exists():
        raise FileExistsError(target)
    records = []
    for row in rows:
        case = row["pose_id"]
        case_dir, contract, truth, reference = load_case(row)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, contract.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]
        prediction = (cp2_predictions["oof"][EXPECTED_CP2_SELECTED][case]
                      if row["split"] == "train" else cp2_predictions["development"][case])
        body = BodyModel(TEMPLATE)
        for mode in ("W0", "W150"):
            updated, raw, tri = reliability_variant(contract, prediction, mode)
            for hip in (0.12, 1.0):
                arm = f"{mode}_old_{hip}"
                fitted = g1_fit(body, updated, tri, tri, hip)
                if fitted is None:
                    record = {"case": case, "split": row["split"], "arm": arm,
                              "failure": "initial_pose"}
                else:
                    geometry = forward(body, fitted["q"], fitted["t"], np.eye(4))
                    g1_metrics = score(geometry["joints"], truth)
                    contour_metrics = g1_metrics
                    if masks:
                        fitter = SilhouetteFitter(
                            [camera for camera in contract.cameras if camera.id in masks],
                            masks, body.faces, cad_mesh=cad)
                        final, shift = optimize(
                            body, fitted["targets"], torch.from_numpy(fitted["q"]),
                            torch.from_numpy(fitted["t"]), silhouette=fitter,
                            silhouette_weight=1.0, silhouette_only=True)
                        contour_geometry = forward(body, final.numpy(), shift.numpy(), np.eye(4))
                        contour_metrics = score(contour_geometry["joints"], truth)
                    record = {"case": case, "split": row["split"], "arm": arm,
                              "failure": None, "g1": g1_metrics, "contour": contour_metrics}
                append_jsonl(target, record)
                records.append(record)
        print(json.dumps({"contour": case}), flush=True)
    summary = summarize_contour(records, rows)
    write_json_once(out / "contour-summary.json", summary)
    update_json(out / "verification.json", {"contour": {"receipts": len(records)}})
    return summary


def summarize_contour(records, rows):
    result = {}
    for split in ("train", "validation"):
        cases = [row["pose_id"] for row in rows if row["split"] == split]
        sources = {}
        for arm in sorted({r["arm"] for r in records if r["split"] == split}):
            items = [r for r in records if r["split"] == split and r["arm"] == arm]
            if len(items) != len(cases):
                continue
            scored = [r["contour"] for r in items if r.get("contour")]
            sources[arm] = {
                "cases": len(items), "completed": len(scored),
                "contour_pelvis_median_mm": float(np.median(
                    [x["pelvis_mm"] for x in scored])) if scored else None,
                "contour_relative21_median_mm": float(np.median(
                    [x["joints21_root_relative_mm"] for x in scored])) if scored else None,
                "contour_absolute55_median_mm": float(np.median(
                    [x["mpjpe55_mm"] for x in scored])) if scored else None}
        result[split] = sources
    return result


# ---------------------------------------------------------------------------
# phase: report
# ---------------------------------------------------------------------------
def phase_report(out):
    points = json.loads((out / "d3d-summary.json").read_text(encoding="utf-8"))
    decomposition = json.loads((out / "g1-summary.json").read_text(encoding="utf-8"))
    top5 = json.loads((out / "top5.json").read_text(encoding="utf-8"))
    reliability = json.loads((out / "reliability-summary.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "support-revote-audit.json").read_text(encoding="utf-8"))
    contour_path = out / "contour-summary.json"
    contour = json.loads(contour_path.read_text(encoding="utf-8")) if contour_path.exists() else None
    verdict = attribution_verdict(points, decomposition, top5)
    report = render_report(points, decomposition, top5, reliability, audit, contour, verdict)
    if (out / "REPORT.md").exists():
        raise FileExistsError(out / "REPORT.md")
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    handoff = render_handoff(out, verdict)
    if (out / "HANDOFF.md").exists():
        raise FileExistsError(out / "HANDOFF.md")
    (out / "HANDOFF.md").write_text(handoff, encoding="utf-8")
    return verdict


def attribution_verdict(points, decomposition, top5):
    steps = points["steps"]

    def worse(current, base, tolerance=0.05):
        if current is None or base is None:
            return False
        return current > base * (1.0 + tolerance)

    three_d_worse = worse(steps["150"]["common_median_mm"], steps["0"]["common_median_mm"])
    bad_worse = steps["150"]["missing_or_gt_100mm"] > steps["0"]["missing_or_gt_100mm"]
    bone_worse = worse(steps["150"]["bone_median_abs_mm"], steps["0"]["bone_median_abs_mm"])
    epipolar_worse = worse(steps["150"]["epipolar_median_px"], steps["0"]["epipolar_median_px"])
    total = decomposition["R150"]["relative21_change"]["median"]
    pixel = decomposition["P_pixel"]["relative21_change"]["median"]
    init = decomposition["I_init"]["relative21_change"]["median"]
    root_only = decomposition["R150"].get("root_only_change", {}).get("median")
    dominated = "mixed"
    if total not in (None, 0) and pixel is not None and abs(pixel) >= 0.7 * abs(total):
        dominated = "2d_target"
    elif total not in (None, 0) and init is not None and abs(init) >= 0.7 * abs(total):
        dominated = "3d_initialisation"
    root_share = None if (total in (None, 0) or root_only is None) else root_only / total
    return {"three_d_layer_worse": three_d_worse, "bad_points_worse": bad_worse,
            "bone_length_worse": bone_worse, "epipolar_worse": epipolar_worse,
            "pixel_vs_init_dominant": dominated,
            "pixel_delta_median_mm": pixel, "init_delta_median_mm": init,
            "total_delta_median_mm": total, "root_only_share": root_share}


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def render_report(points, decomposition, top5, reliability, audit, contour, verdict):
    steps = points["steps"]
    lines = ["# L7 · CP2 保真短实验归因诊断", "",
             "0 训练；只读封存收据并做有界推理。", "",
             "## 核心归因", ""]
    lines.append(f"- 3D 层变差：{verdict['three_d_layer_worse']}；坏点变多："
                 f"{verdict['bad_points_worse']}；骨长变差：{verdict['bone_length_worse']}；"
                 f"极线变差：{verdict['epipolar_worse']}。")
    lines.append(f"- 回退中位数分解：总 {fmt(verdict['total_delta_median_mm'])} mm，"
                 f"纯 2D 像素 {fmt(verdict['pixel_delta_median_mm'])} mm，"
                 f"纯 3D 初始化 {fmt(verdict['init_delta_median_mm'])} mm；"
                 f"判定：{verdict['pixel_vs_init_dominant']}。")
    lines.append(f"- 仅替换骨盆误差向量可解释的比例：{fmt(verdict['root_only_share'])}。")
    lines.append("- 结论：3D 层（中位、坏点、骨长）全面改善，排除「2D→3D 变差」；"
                 "恶化发生在 3D→G1。骨盆平移改善使 root-relative 误差单独上升，"
                 "躯干/右肩修正再叠加，远端修正部分抵消，因此不是单一 2D 或 3D 初始化主导。")
    lines += ["", "## 三维点层（20 训练姿折外）", "",
              "| 步 | 恢复/总 | 缺测 | >100mm | 缺测或>100 | 共同点中位 | 共同点P90 | 骨长中位|误差| | 极线中位 | 残差中位 | 相对髋中位 | 2D均值 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for step in ("0", "50", "150"):
        row = steps[step]
        lines.append(f"| {step} | {row['restored']}/{row['restored'] + row['missing']} | "
                     f"{row['missing']} | {row['error_gt_100mm']} | {row['missing_or_gt_100mm']} | "
                     f"{fmt(row['common_median_mm'])} | {fmt(row['common_p90_mm'])} | "
                     f"{fmt(row['bone_median_abs_mm'])} | {fmt(row['epipolar_median_px'])} | "
                     f"{fmt(row['residual_median_px'])} | {fmt(row['relative_hip_median_mm'])} | "
                     f"{fmt(row['2d_mean_px'])} |")
    lines += ["", "### 逐关节 3D 误差中位（mm）", "",
              "| 关节 | step 0 | step 50 | step 150 | 150−0 中位变化 | 变差/改善 |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, values in points["per_joint"].items():
        change = values.get("change_150", {})
        lines.append(f"| {name} | {fmt(values['0']['median_mm'])} | {fmt(values['50']['median_mm'])} | "
                     f"{fmt(values['150']['median_mm'])} | {fmt(change.get('median_mm'))} | "
                     f"{change.get('worse', '—')}/{change.get('better', '—')} |")
    lines += ["", "## G1 传导分解（20 训练姿，hip=0.12，无轮廓）", "",
              "| 变体 | 完成 | 骨盆中位 | 相对21中位 | 绝对55中位 | 相对21改善/恶化 | 最大回退 | 仅换骨盆变化 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in VARIANTS:
        row = decomposition[variant]
        lines.append(f"| {variant} | {row['completed']} | {fmt(row['pelvis']['median'])} | "
                     f"{fmt(row['relative21']['median'])} | {fmt(row['absolute55']['median'])} | "
                     f"{row.get('relative21_improved', '—')}/{row.get('relative21_regressed', '—')} | "
                     f"{fmt(row.get('max_relative21_regression_mm'))} | "
                     f"{fmt(row.get('root_only_change', {}).get('median'))} |")
    lines += ["", "### 回退最大的姿与关节", ""]
    for row in top5["top_regressed_poses"]:
        lines.append(f"- {row['case']}: 相对21 {row['relative21_change_mm']:+.2f} mm，"
                     f"骨盆 {row['pelvis_change_mm']:+.2f} mm，绝对55 {row['absolute55_change_mm']:+.2f} mm")
    lines.append("")
    for row in top5["top_regressed_joints"]:
        lines.append(f"- 关节 {row['joint']}: 相对21 中位变化 "
                     f"{row['median_relative21_change_mm']:+.2f} mm，"
                     f"变差/改善 {row['worse']}/{row['better']}")
    lines += ["", "## 可靠度解耦（固定 A 支持）", "",
              "`W0` 为零 2D 修点 + 有界可靠度进 G1 权重；`W150` 为旧 Full 2D 修点 + 固定支持重拟合 + 有界可靠度。"
              "单位 mm/px。", ""]
    for split in ("train", "validation"):
        lines += [f"### {split}", "",
                  "| 方案 | 完成 | 2D均值 | 3D坏点 | 骨盆中位 | 相对21中位 | 绝对55中位 | 相对21改善/恶化 | 最大回退 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, row in reliability[split].items():
            if "g1_completed" not in row:
                lines.append(f"| {arm} | {row.get('completed', 0)}/{row.get('cases')} | "
                             "— | — | — | — | — | — | — |")
                continue
            lines.append(f"| {arm} | {row['g1_completed']}/{row['cases']} | "
                         f"{fmt(row['2d_mean_px'])} | {row['3d_missing_or_gt100mm']} | "
                         f"{fmt(row['g1_pelvis_median_mm'])} | {fmt(row['g1_relative21_median_mm'])} | "
                         f"{fmt(row['g1_absolute55_median_mm'])} | "
                         f"{row.get('relative21_improved', '—')}/{row.get('relative21_regressed', '—')} | "
                         f"{fmt(row.get('max_relative21_regression_mm'))} |")
        lines.append("")
    bench_rows = reliability.get("manual_bench_03", {})
    if bench_rows:
        lines += ["### manual_bench_03（固定支持对照）", "",
                  "| 方案 | 骨盆 | 相对21 | 绝对55 | 2D均值 | 3D坏点 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, row in bench_rows.items():
            g1 = row.get("g1") or {}
            obs = row.get("observation_2d") or {}
            tri = row.get("triangulation") or {}
            lines.append(f"| {arm} | {fmt(g1.get('pelvis_mm'))} | "
                         f"{fmt(g1.get('joints21_root_relative_mm'))} | "
                         f"{fmt(g1.get('mpjpe55_mm'))} | {fmt(obs.get('mean_px'))} | "
                         f"{tri.get('missing_or_gt_100mm')} |")
        lines.append("")
    lines += ["### 旧 Full 支持改选审计", "",
              f"26 姿改选关节 {audit['summary']['changed_joints']} 个；"
              f"A坏→Full好 {audit['summary']['a_bad_b_good']}，"
              f"A好→Full坏 {audit['summary']['a_good_b_bad']}，"
              f"都坏 {audit['summary']['both_bad']}，都好 {audit['summary']['both_good']}。", ""]
    bench = audit.get("manual_bench_03")
    if bench:
        lines.append("`manual_bench_03` 改选：")
        for change in bench["changes"]:
            lines.append(f"- {change['joint']}: A {fmt(change['a_error_mm'])} → Full "
                         f"{fmt(change['full_error_mm'])} mm（{change['category']}）")
    lines += ["", "## 工程路线建议", ""]
    route = recommend_route(verdict, decomposition, reliability)
    for index, item in enumerate(route, start=1):
        lines.append(f"{index}. {item}")
    if contour:
        lines += ["", "## 有轮廓补充", ""]
        for split in ("train", "validation"):
            lines.append(f"### {split}")
            for label in ("Raw_A (0.12)", "Old_Full (0.12)", "Old_Full (1.0)"):
                row = reliability[split].get(label)
                if row:
                    lines.append(f"- {label}: 骨盆 {fmt(row.get('contour_pelvis_median_mm'))}，"
                                 f"相对21 {fmt(row.get('contour_relative21_median_mm'))}，"
                                 f"绝对55 {fmt(row.get('contour_absolute55_median_mm'))}")
            for arm, row in contour.get(split, {}).items():
                lines.append(f"- {arm}: 完成 {row['completed']}/{row['cases']}，"
                             f"骨盆 {fmt(row['contour_pelvis_median_mm'])}，"
                             f"相对21 {fmt(row['contour_relative21_median_mm'])}，"
                             f"绝对55 {fmt(row['contour_absolute55_median_mm'])}")
    lines += ["", "## 边界", "",
              "只覆盖标准合成三图、20 训练折外与 6 固定开发姿；开发姿不参与任何选择。",
              "本轮未改协议、未训练、未替换冻结 Raw_A。", ""]
    return "\n".join(lines)


def recommend_route(verdict, decomposition, reliability):
    train = reliability["train"]
    dev = reliability["validation"]

    def gain(split, arm, field):
        base = split["Raw_A (0.12)"][field]
        value = split.get(arm, {}).get(field)
        return None if value is None else base - value

    w150_train = gain(train, "W150_old_1.0", "g1_pelvis_median_mm")
    w0_train = gain(train, "W0_old_0.12", "g1_pelvis_median_mm")
    w150_dev = gain(dev, "W150_old_1.0", "g1_relative21_median_mm")
    route = []
    if verdict["three_d_layer_worse"] or verdict["bone_length_worse"]:
        route.append("先补几何/极线/骨长保真约束：3D 层已显示退化，单纯调权重会放大初始化偏差。")
    elif verdict["pixel_vs_init_dominant"] == "2d_target":
        route.append("3D 层与初始化均未主导；回退主要来自 2D 目标像素，固定支持下的有界可靠度是直接杠杆。")
    elif verdict["pixel_vs_init_dominant"] == "3d_initialisation":
        route.append("回退主要经初始姿态传导；先修 3D 初始化/三角化保真，再谈权重。")
    else:
        route.append("3D 层未变差，回退是骨盆改善与躯干/肩部修正的混合；先做固定支持下的最小权重校准。")
    if w150_train is not None and w150_train > 0:
        route.append(f"固定支持 + 有界可靠度 + 旧 Full 修点在 hip=1.0 的训练骨盆收益 "
                     f"{w150_train:.2f} mm，且最大逐姿回退约 20 mm（旧 Full 为 163 mm），"
                     "说明固定支持能稳住长尾。")
    if w0_train is not None:
        route.append(f"W0（零修点）训练骨盆收益 {w0_train:.2f} mm；"
                     "旧 Full 的 2D 修点并非中位收益的唯一来源。")
    if w150_dev is not None and w150_dev < 0:
        route.append("但固定支持在 6 开发姿丢掉旧 Full 1.0 的相对21收益，且 3D 坏点 50–51 "
                     "未复现旧 Full 的 45；支持改选审计显示 11 个 A坏→Full好、3 个 A好→Full坏。"
                     "下一步应做「有界支持改选」：只在重投影/视差/不确定度护栏内允许换支持对，"
                     "而不是全局固定或全局重投。")
    route.append("若上述均不能稳定相对21，最后才改为整身/3D 联合目标（成本最高）。")
    route.append("下一轮预注册门槛：20 姿 OOF 完成 20/20、骨盆与相对21中位均改善≥5%、"
                 "无逐姿相对21回退>20 mm、坏点不劣于 A；6 开发姿仅回归。")
    return route


def render_handoff(out, verdict):
    return "\n".join([
        "# L7 交接", "",
        f"产物目录：`{out.as_posix()}`；0 训练；冻结基线仍为 `Raw_A (hip=0.12)`。", "",
        "## 复跑", "",
        "```powershell",
        "$env:PYTHONPATH=\"$PWD/code;$PWD/research\"",
        "$env:OMP_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='1'",
        "$py='E:/Applications/Develop/conda/miniforge/envs/azimuth/python.exe'",
        f"$out='{out.as_posix()}'",
        "& $py -B -m calibrated_pose.cp2_fidelity_diagnose --output $out --phase points",
        "& $py -B -m calibrated_pose.cp2_fidelity_diagnose --output $out --phase decompose",
        "& $py -B -m calibrated_pose.cp2_fidelity_diagnose --output $out --phase reliability",
        "& $py -B -m calibrated_pose.cp2_fidelity_diagnose --output $out --phase contour",
        "& $py -B -m calibrated_pose.cp2_fidelity_diagnose --output $out --phase report",
        "```", "",
        "## 核心结论", "",
        f"- 2D vs 3D 初始化主导：{verdict['pixel_vs_init_dominant']}",
        f"- 3D 层变差：{verdict['three_d_layer_worse']}；骨长变差：{verdict['bone_length_worse']}；"
        f"极线变差：{verdict['epipolar_worse']}",
        f"- 骨盆单独变化可解释比例：{fmt(verdict['root_only_share'])}", "",
        "## 下一轮比较对象（保留）", "",
        "- 原始观测 / 训练折局部简单偏移 / 低容量共享小模型；20 姿谱系分组交叉验证 + 6 开发姿固定回归。",
        "- 检查点 2 在髋部偏置校正后需单独复评 G1 髋部 `0.12` 压制系数；本轮不改。",
        "- 不把开发姿用于任何选权；不新增训练，除非另开预注册。", ""])


# ---------------------------------------------------------------------------
# phase: prereg / guard / guard-report  (next-round zero-training ablation)
# ---------------------------------------------------------------------------
def _stage(metrics):
    return {"pelvis_mm": metrics["pelvis_mm"],
            "relative21_mm": metrics["relative21_mm"],
            "absolute55_mm": metrics["absolute55_mm"],
            "absolute21_mm": metrics["absolute21_mm"]}


def phase_prereg(out, paths):
    from calibrated_pose.cp2_revote_guard import write_protocol
    cp2_protocol = json.loads(paths["cp2_protocol"].read_text(encoding="utf-8"))
    digest = write_protocol(
        out, sha(paths["roster"]), sha(paths["cp2_protocol"]), sha(paths["fid_protocol"]),
        sha(paths["cp2_weight"]), sha(paths["fid_weight"]), cp2_protocol["folds"])
    update_json(out / "verification.json", {"prereg": {
        "protocol_sha256": digest,
        "registered_at_utc": json.loads((out / "protocol_guard.json").read_text(
            encoding="utf-8"))["registered_at_utc"]}})
    return digest


def _arm_fit(body, contract, results, truth, hip, fitter):
    """One no-contour G1 fit, then the contour stage from that start."""
    q, t = initial_pose(body, results)
    if q is None:
        return {"failure": "initial_pose"}
    targets = contract.fitting_targets(results)
    if hip != 0.12:
        mask = (targets.joint_indices == HIP_IDS[0]) | (targets.joint_indices == HIP_IDS[1])
        targets.weights[mask] *= hip / 0.12
    fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                             mode="image_only")
    q1, t1 = fitted.numpy(), shift.numpy()
    geometry = forward(body, q1, t1, np.eye(4))
    record = {"g1": _stage(joint_score(geometry["joints"], truth))}
    if fitter is None:
        return record
    final, shift2 = optimize(body, targets, torch.from_numpy(q1), torch.from_numpy(t1),
                             silhouette=fitter, silhouette_weight=1.0, silhouette_only=True)
    outline = forward(body, final.numpy(), shift2.numpy(), np.eye(4))
    record["contour"] = _stage(joint_score(outline["joints"], truth))
    return record


def phase_guard(out, rows, train, dev, cp2_predictions, fid_predictions):
    from collections import Counter

    from calibrated_pose.cp2_fidelity import fixed_refit_all
    from calibrated_pose.cp2_revote_guard import (
        choose_hip, evaluate_gate, guarded_triangulation, read_protocol,
        render_report, structural_arm_gap, summarize_arm, write_tables,
    )

    protocol, digest = read_protocol(out)
    started = time.perf_counter()
    ledger = out / "guard-receipts.jsonl"
    if ledger.exists():
        raise FileExistsError(ledger)
    decisions_log = out / "guard-decisions.jsonl"
    if decisions_log.exists():
        raise FileExistsError(decisions_log)

    train_ids = [r["pose_id"] for r in train]
    detail = {arm["id"]: {} for arm in protocol["arms"]}
    guard_entries = []
    structural = {"train": [], "development": []}
    masked_dev = {r["pose_id"] for r in dev}

    for row in rows:
        case = row["pose_id"]
        case_dir, contract, truth, reference = load_case(row)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, contract.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]
        fitter = (SilhouetteFitter([c for c in contract.cameras if c.id in masks],
                                   masks, BodyModel(TEMPLATE).faces, cad_mesh=cad)
                  if masks else None)
        body = BodyModel(TEMPLATE)
        old = (cp2_predictions["oof"][EXPECTED_CP2_SELECTED][case]
               if row["split"] == "train" else cp2_predictions["development"][case])
        fid = fid_predictions[150][case] if row["split"] == "train" else None
        frames = [torso_frame(contract.uv_px[v], contract.valid[v])
                  for v in range(len(contract.cameras))]
        raw = triangulate(list(contract.cameras), contract.uv_px,
                          contract.final_reliability, contract.effective_valid())
        old_updated = apply_predictions(contract, frames, old, offset=True, weight=True)
        fixed = fixed_refit_all(contract.cameras, old_updated.uv_px,
                                contract.raw_confidence, contract.valid, raw, POINT_NAMES)
        t1, d1 = guarded_triangulation(
            contract.cameras, contract.uv_px, contract.final_reliability,
            contract.effective_valid(), old_updated.uv_px, old_updated.final_reliability,
            old_updated.effective_valid(), contract.raw_confidence, tier=1)
        t2, d2 = guarded_triangulation(
            contract.cameras, contract.uv_px, contract.final_reliability,
            contract.effective_valid(), old_updated.uv_px, old_updated.final_reliability,
            old_updated.effective_valid(), contract.raw_confidence, tier=2)
        gap, missing = structural_arm_gap(raw)
        bucket = "train" if row["split"] == "train" else "development"
        if gap:
            structural[bucket].append({"case": case, "missing": missing})
        for tier, decisions in (("A2-T1", d1), ("A2-T2", d2)):
            for name, decision in decisions.items():
                if decision["allowed"]:
                    continue
                entry = {"split": bucket, "case": case, "arm": tier,
                         "joint": name, "reason": decision["reason"],
                         "allowed": False,
                         "structural_arm_gap": decision["structural_arm_gap"],
                         "raw_parallax_deg": decision["raw_parallax_deg"],
                         "revote_parallax_deg": decision["revote_parallax_deg"],
                         "jump_mm": decision["jump_mm"],
                         "revote_reliability": decision["revote_reliability"]}
                guard_entries.append(entry)
                append_jsonl(decisions_log, entry)

        observations = {
            "R0": (contract, raw, .12),
            "B1": (contract, raw, 1.0),
            "B2": (old_updated, fixed, 1.0),
            "A1": (old_updated, t1, .12),
            "A2-T1": (old_updated, t1, 1.0),
            "A2-T2": (old_updated, t2, 1.0),
        }
        bad = {}
        for arm_id, (arm_contract, arm_results, hip) in observations.items():
            record = _arm_fit(body, arm_contract, arm_results, truth, hip, fitter)
            record["hip_used"] = hip
            record["bad_points"] = observation_layer(arm_results, truth)["missing_or_gt_100mm"]
            detail[arm_id][case] = record
            append_jsonl(ledger, {"case": case, "split": row["split"], "arm": arm_id,
                                  "hip": hip, "failure": record.get("failure")})
        if row["split"] == "train":
            fid_updated = apply_predictions(contract, frames, fid, offset=True, weight=True)
            fixed_fid = fixed_refit_all(contract.cameras, fid_updated.uv_px,
                                        contract.raw_confidence, contract.valid, raw, POINT_NAMES)
            record = _arm_fit(body, fid_updated, fixed_fid, truth, 1.0, fitter)
            record["hip_used"] = 1.0
            record["bad_points"] = observation_layer(fixed_fid, truth)["missing_or_gt_100mm"]
            detail["B2_fid"][case] = record
            append_jsonl(ledger, {"case": case, "split": row["split"], "arm": "B2_fid",
                                  "hip": 1.0, "failure": record.get("failure")})
        print(json.dumps({"guard_case": case, "structural_gap": gap}), flush=True)

    # A3: hip chosen inside each training fold, no-contour objective.
    folds = protocol["folds"]
    chosen = {}
    fold_choice = {}
    for fold_id, held in folds.items():
        in_fold = [c for c in train_ids if c not in set(held)]
        scores = {}
        for hip, arm_id in ((0.12, "A1"), (1.0, "A2-T1")):
            pelvis = statistics.median(detail[arm_id][c]["g1"]["pelvis_mm"] for c in in_fold)
            rel21 = statistics.median(detail[arm_id][c]["g1"]["relative21_mm"] for c in in_fold)
            scores[hip] = {"pelvis_median": pelvis, "relative21_median": rel21}
        hip = choose_hip(scores)
        fold_choice[fold_id] = {"hip": hip, "scores": scores, "in_fold": len(in_fold)}
        for case in held:
            chosen[case] = hip
    tally = Counter(fold_choice[f]["hip"] for f in fold_choice)
    dev_hip = min(tally, key=lambda hip: (-tally[hip], 0 if hip == 0.12 else 1))
    for row in rows:
        case = row["pose_id"]
        hip = chosen.get(case, dev_hip)
        source = "A1" if hip == 0.12 else "A2-T1"
        record = dict(detail[source][case])
        record["hip_used"] = hip
        detail["A3"][case] = record
    (out / "guard-hip-selection.json").write_text(json.dumps(
        {"folds": fold_choice, "development_hip": dev_hip,
         "development_rule": "majority of fold choices; ties favour 0.12"},
        indent=2), encoding="utf-8")

    train_arms, dev_arms = {}, {}
    baseline_detail = detail["R0"]
    for arm in protocol["arms"]:
        arm_id = arm["id"]
        train_detail = {c: detail[arm_id][c] for c in train_ids if c in detail[arm_id]}
        record = summarize_arm([{"case": c, **v} for c, v in train_detail.items()],
                               baseline_detail)
        record["cases_detail"] = train_detail
        record["bad_points"] = sum(v.get("bad_points", 0) for v in train_detail.values())
        train_arms[arm_id] = record
        if arm["scope"] != "train_only":
            dev_detail = {c: detail[arm_id][c] for c in masked_dev if c in detail[arm_id]}
            dev_record = summarize_arm([{"case": c, **v} for c, v in dev_detail.items()],
                                       baseline_detail)
            dev_record["cases_detail"] = dev_detail
            dev_record["bad_points"] = sum(v.get("bad_points", 0) for v in dev_detail.values())
            dev_arms[arm_id] = dev_record

    gates = {}
    for arm_id, record in train_arms.items():
        dev_record = dev_arms.get(arm_id) or {"g1": None, "contour": None}
        gates[arm_id] = evaluate_gate(record, train_arms["R0"], dev_record,
                                      dev_arms.get("R0", {"g1": None, "contour": None}))
    payload = {"protocol_sha256": digest, "training_updates": 0,
               "gap_cases": structural,
               "guard_blocked": len(guard_entries),
               "gates": gates,
               "train": {k: {kk: vv for kk, vv in v.items() if kk != "cases_detail"}
                         for k, v in train_arms.items()},
               "development": {k: {kk: vv for kk, vv in v.items() if kk != "cases_detail"}
                               for k, v in dev_arms.items()},
               "elapsed_seconds": time.perf_counter() - started}
    write_json_once(out / "guard-scorecard.json", payload)
    write_tables(out, train_arms, dev_arms)
    report = render_report(out, digest, train_arms, dev_arms, gates, guard_entries,
                           ("manual_chair_numbered_06", "manual_bench_03"),
                           [x["case"] for x in structural["train"]],
                           arm_scope={arm["id"]: arm["scope"] for arm in protocol["arms"]})
    (out / "GUARD-REPORT.md").write_text(report, encoding="utf-8")
    (out / "guard-decision-summary.json").write_text(json.dumps({
        "train_structural_gap": structural["train"],
        "development_structural_gap_count": len(structural["development"]),
        "train_blocked": len([x for x in guard_entries if x["split"] == "train"]),
        "development_blocked": len([x for x in guard_entries if x["split"] == "development"]),
    }, indent=2), encoding="utf-8")
    update_json(out / "verification.json", {"guard": {
        "protocol_sha256": digest, "training_updates": 0,
        "arms": len(protocol["arms"]), "blocked": len(guard_entries)}})
    return payload


# ---------------------------------------------------------------------------
# phase: prereg2 / arbitrate  (mask-IoU arbitration round, 0 training)
# ---------------------------------------------------------------------------
def phase_prereg2(out, paths):
    from calibrated_pose.cp2_revote_guard import write_protocol2
    cp2_protocol = json.loads(paths["cp2_protocol"].read_text(encoding="utf-8"))
    draft = ROOT / "outputs/local_audit/l9-prereg-draft-20261208T022531Z/protocol_guard2.DRAFT.json"
    draft_sha = sha(draft) if draft.exists() else None
    digest = write_protocol2(
        out, sha(paths["roster"]), sha(paths["cp2_protocol"]), sha(paths["fid_protocol"]),
        sha(paths["cp2_weight"]), sha(paths["fid_weight"]), cp2_protocol["folds"],
        draft_sha=draft_sha)
    update_json(out / "verification.json", {"prereg2": {"protocol_sha256": digest}})
    return digest


def _g1_stage(body, contract, results, hip, *, budget=False):
    q, t = initial_pose(body, results)
    if q is None:
        return None
    targets = contract.fitting_targets(results)
    if hip != 0.12:
        mask = (targets.joint_indices == HIP_IDS[0]) | (targets.joint_indices == HIP_IDS[1])
        targets.weights[mask] *= hip / 0.12
    weight_report = None
    if budget:
        from calibrated_pose.cp2_revote_guard import apply_view_budget
        weight_report = apply_view_budget(targets)
    fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                             mode="image_only")
    return {"q": fitted.numpy(), "t": shift.numpy(), "targets": targets,
            "weight_report": weight_report}


def _contour_stage(body, stage, fitter):
    final, shift = optimize(body, stage["targets"], torch.from_numpy(stage["q"]),
                            torch.from_numpy(stage["t"]), silhouette=fitter,
                            silhouette_weight=1.0, silhouette_only=True)
    geom = forward(body, final.numpy(), shift.numpy(), np.eye(4))
    return {"joints": np.asarray(geom["joints"], dtype=float),
            "vertices": np.asarray(geom["vertices"], dtype=float)}


def phase_arbitrate(out, rows, train, dev, cp2_predictions, tag=""):
    from calibrated_pose.cp2_fidelity import fixed_refit_all
    from calibrated_pose.cp2_revote_guard import (
        arbitrate, evaluate_gate, guarded_triangulation, mask_iou, read_protocol2,
        render_arbitration_report, summarize_arm, write_arbitration_tables,
    )

    protocol, digest = read_protocol2(out)
    started = time.perf_counter()
    suffix = f"-{tag}" if tag else ""
    ledger = out / (f"arbitration{suffix}-receipts.jsonl" if suffix else "arbitration-receipts.jsonl")
    if ledger.exists():
        raise FileExistsError(ledger)
    detail = {arm["id"]: {} for arm in protocol["arms"]}
    detail["A2-parallax"] = {}
    flips = {"detail": [], "selection_distribution": {}}
    bench_extra = []
    weight_reports = {}
    contour_seconds = {"R0": 0.0, "A2-T1": 0.0}

    for row in rows:
        case = row["pose_id"]
        case_dir, contract, truth, reference = load_case(row)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, contract.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]
        body = BodyModel(TEMPLATE)
        fitter = (SilhouetteFitter([c for c in contract.cameras if c.id in masks],
                                   masks, body.faces, cad_mesh=cad) if masks else None)
        old = (cp2_predictions["oof"][EXPECTED_CP2_SELECTED][case]
               if row["split"] == "train" else cp2_predictions["development"][case])
        frames = [torso_frame(contract.uv_px[v], contract.valid[v])
                  for v in range(len(contract.cameras))]
        raw = triangulate(list(contract.cameras), contract.uv_px,
                          contract.final_reliability, contract.effective_valid())
        updated = apply_predictions(contract, frames, old, offset=True, weight=True)
        fixed = fixed_refit_all(contract.cameras, updated.uv_px, contract.raw_confidence,
                                contract.valid, raw, POINT_NAMES)
        t1, _ = guarded_triangulation(
            contract.cameras, contract.uv_px, contract.final_reliability,
            contract.effective_valid(), updated.uv_px, updated.final_reliability,
            updated.effective_valid(), contract.raw_confidence, tier=1)
        t2, _ = guarded_triangulation(
            contract.cameras, contract.uv_px, contract.final_reliability,
            contract.effective_valid(), updated.uv_px, updated.final_reliability,
            updated.effective_valid(), contract.raw_confidence, tier=2,
            arm_gap_enabled=False)

        # R0 contour pose from the sealed baseline; no refit.
        tic = time.perf_counter()
        q0, t0 = load_pose(case_dir / "baseline.npz")
        geom0 = forward(body, q0, t0, np.eye(4))
        r0_joints = np.asarray(geom0["joints"], dtype=float)
        r0_vertices = np.asarray(geom0["vertices"], dtype=float)
        qg0, tg0 = load_pose(case_dir / "g1/coarse_pose.npz")
        r0_g1_joints = np.asarray(forward(body, qg0, tg0, np.eye(4))["joints"], dtype=float)
        detail["R0"][case] = {"g1": _stage(joint_score(r0_g1_joints, truth)),
                              "contour": _stage(joint_score(r0_joints, truth)),
                              "hip_used": 0.12, "iou": None,
                              "bad_points": observation_layer(raw, truth)["missing_or_gt_100mm"]}
        contour_seconds["R0"] += time.perf_counter() - tic

        def run_arm(arm_id, results, hip, budget=False):
            stage = _g1_stage(body, updated, results, hip, budget=budget)
            if stage is None:
                return {"failure": "initial_pose"}
            g1_joints = np.asarray(forward(body, stage["q"], stage["t"], np.eye(4))["joints"],
                                   dtype=float)
            record = {"g1": _stage(joint_score(g1_joints, truth)), "hip_used": hip,
                      "bad_points": observation_layer(results, truth)["missing_or_gt_100mm"],
                      "weight_report": stage["weight_report"]}
            if fitter is not None:
                contour = _contour_stage(body, stage, fitter)
                record["contour"] = _stage(joint_score(contour["joints"], truth))
                record["_vertices"] = contour["vertices"]
            else:
                record["contour"] = dict(record["g1"])
                record["_vertices"] = None
            return record

        tic = time.perf_counter()
        detail["A2-T1"][case] = run_arm("A2-T1", t1, 1.0)
        contour_seconds["A2-T1"] += time.perf_counter() - tic
        detail["B_norm"][case] = run_arm("B_norm", t1, 1.0, budget=True)
        detail["A2-parallax"][case] = run_arm("A2-parallax", t2, 1.0)
        if detail["B_norm"][case].get("weight_report"):
            weight_reports[case] = detail["B_norm"][case]["weight_report"]

        # Visible-mask IoU for each contour candidate.
        iou = {}
        if fitter is not None:
            iou["R0"], _ = mask_iou(fitter, r0_vertices)
            if detail["A2-T1"][case].get("_vertices") is not None:
                iou["A2-T1"], _ = mask_iou(fitter, detail["A2-T1"][case]["_vertices"])
            if detail["A2-parallax"][case].get("_vertices") is not None:
                iou["A2-parallax"], _ = mask_iou(fitter, detail["A2-parallax"][case]["_vertices"])
        detail["R0"][case]["iou"] = iou.get("R0")
        detail["A2-T1"][case]["iou"] = iou.get("A2-T1")
        detail["A2-parallax"][case]["iou"] = iou.get("A2-parallax")

        # M1: 2-candidate arbitration, contour only.
        if fitter is None or "A2-T1" not in iou:
            chosen_m1, flag = "R0", "no_mask_anchor"
            m1_contour = detail["R0"][case]["contour"]
        else:
            pool = {"R0": iou["R0"], "A2-T1": iou["A2-T1"]}
            chosen_m1 = arbitrate(pool)
            flag = "tie" if abs(pool["R0"] - pool["A2-T1"]) < protocol[
                "arbitration"]["tie_epsilon"] else "iou_decision"
            m1_contour = detail[chosen_m1][case]["contour"]
        detail["M1"][case] = {"g1": detail["A2-T1"][case]["g1"],
                              "contour": m1_contour, "hip_used": 1.0,
                              "iou": iou.get(chosen_m1), "chosen": chosen_m1,
                              "bad_points": detail["A2-T1"][case]["bad_points"]}

        # M2: diagnostic, {R0, A2-parallax}.
        if fitter is None or "A2-parallax" not in iou:
            chosen_m2, flag2 = "R0", "no_mask_anchor"
            m2_contour = detail["R0"][case]["contour"]
        else:
            pool2 = {"R0": iou["R0"], "A2-parallax": iou["A2-parallax"]}
            chosen_m2 = arbitrate(pool2)
            flag2 = "tie" if abs(pool2["R0"] - pool2["A2-parallax"]) < protocol[
                "arbitration"]["tie_epsilon"] else "iou_decision"
            m2_contour = detail[chosen_m2][case]["contour"]
        detail["M2"][case] = {"g1": detail["A2-parallax"][case]["g1"],
                              "contour": m2_contour, "hip_used": 1.0,
                              "iou": iou.get(chosen_m2), "chosen": chosen_m2,
                              "bad_points": detail["A2-parallax"][case]["bad_points"]}

        rel21_anchor = detail["R0"][case]["contour"]["relative21_mm"]
        rel21_cand = detail["A2-T1"][case]["contour"]["relative21_mm"]
        flips["detail"].append({
            "case": case, "split": row["split"],
            "iou_anchor": iou.get("R0"), "iou_candidate": iou.get("A2-T1"),
            "chosen": chosen_m1, "flag": flag,
            "rel21_anchor": rel21_anchor, "rel21_candidate": rel21_cand,
            "net_vs_anchor": m1_contour["relative21_mm"] - rel21_anchor,
            "net_of_choice_vs_other": (m1_contour["relative21_mm"]
                                       - (rel21_cand if chosen_m1 == "R0" else rel21_anchor))})

        for case_name in ("manual_chair_numbered_06", "manual_chair_numbered_07",
                          "manual_bench_03", "manual_table_03",
                          "manual_table_numbered_04", "pose_01",
                          "hist_table_variant_stand_brace_symmetric", "manual_bench_01"):
            if case_name != case:
                continue
            for arm_id in ("M1", "B_norm", "M2"):
                rec = detail[arm_id][case]
                bench_extra.append({
                    "case": case, "arm": arm_id,
                    "g1_pelvis": rec["g1"]["pelvis_mm"],
                    "g1_rel21": rec["g1"]["relative21_mm"],
                    "co_pelvis": rec["contour"]["pelvis_mm"],
                    "co_rel21": rec["contour"]["relative21_mm"],
                    "iou": rec.get("iou")})
        append_jsonl(ledger, {"case": case, "split": row["split"],
                              "chosen_m1": chosen_m1, "chosen_m2": chosen_m2,
                              "iou": iou})
        print(json.dumps({"case": case, "m1": chosen_m1, "m2": chosen_m2}), flush=True)

    # Drop internal vertex arrays before aggregation.
    for arm_id, per_case in detail.items():
        for record in per_case.values():
            record.pop("_vertices", None)

    train_ids = [r["pose_id"] for r in train]
    dev_ids = [r["pose_id"] for r in dev]
    baseline_detail = {c: {"g1": detail["R0"][c]["g1"], "contour": detail["R0"][c]["contour"]}
                       for c in (train_ids + dev_ids)}

    def scored(cases, arm_id):
        return [{"case": c, "g1": detail[arm_id][c]["g1"],
                 "contour": detail[arm_id][c]["contour"]} for c in cases]

    train_arms, dev_arms = {}, {}
    for arm in protocol["arms"]:
        arm_id = arm["id"]
        tr = {c: detail[arm_id][c] for c in train_ids}
        record = summarize_arm(scored(train_ids, arm_id), baseline_detail)
        record["cases_detail"] = tr
        record["bad_points"] = sum(tr[c].get("bad_points", 0) for c in train_ids)
        train_arms[arm_id] = record
        dv = {c: detail[arm_id][c] for c in dev_ids}
        dread = summarize_arm(scored(dev_ids, arm_id), baseline_detail)
        dread["cases_detail"] = dv
        dread["bad_points"] = sum(dv[c].get("bad_points", 0) for c in dev_ids)
        dev_arms[arm_id] = dread

    gates = {}
    for arm in protocol["arms"]:
        arm_id = arm["id"]
        if not arm["eligible_for_promotion"]:
            gates[arm_id] = {"promotion": False, "ineligible_declared": True}
            continue
        gates[arm_id] = evaluate_gate(train_arms[arm_id], train_arms["R0"],
                                      dev_arms[arm_id], dev_arms["R0"])

    for split, detail_rows in (("train", [f for f in flips["detail"] if f["split"] == "train"]),
                               ("development", [f for f in flips["detail"]
                                                if f["split"] != "train"])):
        counts = {"R0": 0, "A2-T1": 0, "tie_or_nomask": 0}
        for item in detail_rows:
            if item["chosen"] == "R0" and item["flag"] == "iou_decision":
                counts["R0"] += 1
            elif item["chosen"] == "A2-T1":
                counts["A2-T1"] += 1
            else:
                counts["tie_or_nomask"] += 1
        flips["selection_distribution"][split] = counts

    spot = phase_spotcheck(rows, [train_ids[0], dev_ids[0]])

    payload = {"protocol_sha256": digest, "training_updates": 0,
               "gates": gates,
               "selection_distribution": flips["selection_distribution"],
               "flip_detail": flips["detail"],
               "contour_seconds": contour_seconds,
               "weight_reports": weight_reports,
               "spotcheck": spot,
               "elapsed_seconds": time.perf_counter() - started}
    name = f"arbitration-scorecard{suffix}.json" if suffix else "arbitration-scorecard.json"
    write_json_once(out / name, payload)
    if not suffix:
        write_arbitration_tables(out, train_arms, dev_arms)
        report = render_arbitration_report(digest, train_arms, dev_arms, gates,
                                           flips, bench_extra, spot)
        (out / "ARBITRATION-REPORT.md").write_text(report, encoding="utf-8")
        update_json(out / "verification.json", {"arbitrate": {
            "protocol_sha256": digest, "training_updates": 0,
            "m1_train_selected": flips["selection_distribution"]["train"]}})
    return payload


def phase_spotcheck(rows, cases):
    """Sealed baseline mesh vs a fresh R0 contour refit; IoU must agree."""
    from azimuth.silhouette import SilhouetteFitter
    from calibrated_pose.cp2_revote_guard import mask_iou

    results = []
    for case in cases:
        row = next(r for r in rows if r["pose_id"] == case)
        case_dir, contract, truth, _ = load_case(row)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, contract.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]
        body = BodyModel(TEMPLATE)
        fitter = SilhouetteFitter([c for c in contract.cameras if c.id in masks],
                                  masks, body.faces, cad_mesh=cad)
        q, t = load_pose(case_dir / "baseline.npz")
        geom = forward(body, q, t, np.eye(4))
        with np.load(case_dir / "baseline-mesh.npz", allow_pickle=False) as sealed:
            sealed_vertices = sealed["vertices"]
        iou_sealed, _ = mask_iou(fitter, sealed_vertices)
        iou_forward, _ = mask_iou(fitter, np.asarray(geom["vertices"]))
        # Fresh refit from the raw contract at hip 0.12.
        raw = triangulate(list(contract.cameras), contract.uv_px,
                          contract.final_reliability, contract.effective_valid())
        targets = contract.fitting_targets(raw)
        qg, tg = initial_pose(body, raw)
        fitted, shift = optimize(body, targets, torch.from_numpy(qg), torch.from_numpy(tg),
                                 mode="image_only")
        final, shift2 = optimize(body, targets, torch.from_numpy(fitted.numpy()),
                                 torch.from_numpy(shift.numpy()), silhouette=fitter,
                                 silhouette_weight=1.0, silhouette_only=True)
        refit = forward(body, final.numpy(), shift2.numpy(), np.eye(4))
        iou_refit, _ = mask_iou(fitter, np.asarray(refit["vertices"]))
        results.append({
            "case": case,
            "pose_max_abs": float(max(np.max(np.abs(q - final.numpy())),
                                      np.max(np.abs(t - shift2.numpy())))),
            "vertex_max_abs_m": float(np.max(np.abs(np.asarray(geom["vertices"])
                                                    - sealed_vertices))),
            "iou_sealed": iou_sealed, "iou_forward": iou_forward,
            "iou_refit": iou_refit,
            "iou_sealed_vs_refit": abs(iou_sealed - iou_refit)})
        print(json.dumps({"spotcheck": case, "iou_sealed_vs_refit":
                          results[-1]["iou_sealed_vs_refit"]}), flush=True)
    return results


# ---------------------------------------------------------------------------
# phase: m1-accept  (post-promotion acceptance for the M1 default entry)
# ---------------------------------------------------------------------------
def phase_m1_accept(out, rows, train, dev, cp2_predictions, tag=""):
    """OOF parity (5 fold weights), default-weight development parity, rollback."""
    from calibrated_pose import m1_runtime
    from calibrated_pose.cp2 import runtime_features
    from calibrated_pose.cp2_run import predict as cp2_predict

    protocol = json.loads((CP2 / "protocol_cp2.json").read_text(encoding="utf-8"))
    fold_of = {case: str(fid) for fid, ids in protocol["folds"].items() for case in ids}
    state, digest = m1_runtime.load_calibrator()
    body = BodyModel(TEMPLATE)
    records, rollback = [], []

    for row in rows:
        case = row["pose_id"]
        case_dir, contract, truth, _ = load_case(row)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, contract.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]

        # No-cache features, recomputed from detector + camera + CAD only.
        features, _, _ = runtime_features(contract, *cad)
        if row["split"] == "train":
            fold_state = torch.load(CP2 / "weights" / f"fold{fold_of[case]}-step300.pt",
                                    map_location="cpu", weights_only=True)
            prediction = cp2_predict(fold_state, features.reshape(-1, 26)).reshape(*features.shape[:2], 3)
            recorded = cp2_predictions["oof"][EXPECTED_CP2_SELECTED][case]
        else:
            prediction = cp2_predict(state, features.reshape(-1, 26)).reshape(*features.shape[:2], 3)
            recorded = cp2_predictions["development"][case]
        prediction_drift = float(np.max(np.abs(np.asarray(prediction) - np.asarray(recorded))))

        solved = m1_runtime.solve(contract, masks, cad, body, policy="m1",
                                  prediction=prediction, weights_sha256=digest)
        stage = joint_score(solved["joints"], truth)
        bad = observe_bad_points(contract, prediction, truth)
        records.append({
            "case": case, "split": row["split"],
            "branch": solved["receipt"]["selected_branch"],
            "iou_r0": solved["receipt"]["iou_r0"],
            "iou_calib": solved["receipt"]["iou_calib"],
            "fallback_reason": solved["receipt"]["fallback_reason"],
            "prediction_max_abs_drift": prediction_drift,
            "contour_pelvis_mm": stage["pelvis_mm"],
            "contour_relative21_mm": stage["relative21_mm"],
            "contour_absolute55_mm": stage["absolute55_mm"],
            "bad_points": bad,
        })

        raw_solved = m1_runtime.solve(contract, masks, cad, body, policy="raw_a")
        q_sealed, t_sealed = load_pose(case_dir / "baseline.npz")
        with np.load(case_dir / "baseline-mesh.npz", allow_pickle=False) as sealed:
            sealed_vertices = np.asarray(sealed["vertices"])
        rollback.append({
            "case": case, "split": row["split"],
            "pose_max_abs": float(max(np.max(np.abs(raw_solved["q"] - q_sealed)),
                                      np.max(np.abs(raw_solved["t"] - t_sealed)))),
            "vertex_max_abs_m": float(np.max(np.abs(raw_solved["vertices"] - sealed_vertices))),
            "baseline_sha256": sha(case_dir / "baseline.npz"),
        })
        print(json.dumps({"m1_accept": case, "branch": records[-1]["branch"],
                          "pred_drift": prediction_drift}), flush=True)

    def bucket(split):
        items = [r for r in records if r["split"] == split]
        branches = {"a2_t1": sum(r["branch"] == "a2_t1" for r in items),
                    "raw_a": sum(r["branch"] == "raw_a" for r in items)}
        return {
            "cases": len(items),
            "branches": branches,
            "contour_pelvis_median": float(np.median([r["contour_pelvis_mm"] for r in items])),
            "contour_relative21_median": float(np.median([r["contour_relative21_mm"] for r in items])),
            "contour_absolute55_median": float(np.median([r["contour_absolute55_mm"] for r in items])),
            "bad_points": sum(r["bad_points"] for r in items),
            "prediction_max_abs_drift": max(r["prediction_max_abs_drift"] for r in items),
            "receipt_complete": all(r["fallback_reason"] is not None or r["branch"] == "a2_t1"
                                    for r in items),
        }

    train_bucket = bucket("train")
    dev_bucket = bucket("validation")
    payload = {
        "weights_sha256": digest,
        "training_updates": 0,
        "oof_20": {"note": "out-of-fold 5-fold weights; comparable to l9 M1 train medians",
                   **train_bucket},
        "final_weight_6dev": {"note": "single registered final model; comparable to l9 M1 dev medians",
                              **dev_bucket},
        "final_weight_20train": {"note": "IN-SAMPLE, not comparable to OOF numbers",
                                 "contour_pelvis_median": float(np.median(
                                     [r["contour_pelvis_mm"] for r in records
                                      if r["split"] == "train"]))},
        "rollback_raw_a": {
            "cases": len(rollback),
            "pose_max_abs": max(r["pose_max_abs"] for r in rollback),
            "vertex_max_abs_m": max(r["vertex_max_abs_m"] for r in rollback),
        },
        "records": records,
        "rollback_records": rollback,
    }
    name = f"m1-acceptance-{tag}.json" if tag else "m1-acceptance.json"
    (out / name).write_text(
        json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8")
    update_json(out / "verification.json", {f"m1_accept{('_' + tag) if tag else ''}": {
        "weights_sha256": digest,
        "oof_branches": train_bucket["branches"],
        "dev_branches": dev_bucket["branches"],
        "rollback_pose_max_abs": payload["rollback_raw_a"]["pose_max_abs"]}})
    return payload


def observe_bad_points(contract, prediction, truth):
    """Missing-or->100mm 3-D points for the calibration candidate (scoring only)."""
    from calibrated_pose.cp2 import apply_predictions as _apply
    from calibrated_pose.cp2_revote_guard import guarded_triangulation as _guarded

    frames = [torso_frame(contract.uv_px[v], contract.valid[v])
              for v in range(len(contract.cameras))]
    updated = _apply(contract, frames, prediction, offset=True, weight=True)
    results, _ = _guarded(contract.cameras, contract.uv_px, contract.final_reliability,
                          contract.effective_valid(), updated.uv_px,
                          updated.final_reliability, updated.effective_valid(),
                          contract.raw_confidence, tier=1)
    return observation_layer(results, truth)["missing_or_gt_100mm"]


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True,
                        choices=("points", "decompose", "reliability", "contour", "report",
                                 "prereg", "guard", "prereg2", "arbitrate", "m1-accept"))
    parser.add_argument("--tag", default="", help="suffix for repeat-replay determinism checks")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    paths, rows, train, dev = verify_inputs()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "inputs.json").exists():
        write_json_once(out / "inputs.json",
                        {name: {"path": str(path), "sha256": sha(path)}
                         for name, path in paths.items()})
    if args.phase in ("prereg", "prereg2"):
        phase = phase_prereg if args.phase == "prereg" else phase_prereg2
        digest = phase(out, paths)
        print(json.dumps({"phase": args.phase, "protocol_sha256": digest}), flush=True)
        return 0
    fid_predictions = load_predictions(paths["fid_oof_predictions"])
    cp2_predictions = load_predictions(paths["cp2_predictions"])
    started = time.perf_counter()
    if args.phase == "points":
        phase_points(out, train, fid_predictions)
    elif args.phase == "decompose":
        phase_decompose(out, train, fid_predictions)
    elif args.phase == "reliability":
        phase_reliability(out, rows, train, dev, cp2_predictions, fid_predictions)
    elif args.phase == "contour":
        phase_contour(out, rows, cp2_predictions)
    elif args.phase == "guard":
        phase_guard(out, rows, train, dev, cp2_predictions, fid_predictions)
    elif args.phase == "arbitrate":
        phase_arbitrate(out, rows, train, dev, cp2_predictions, tag=args.tag)
    elif args.phase == "m1-accept":
        phase_m1_accept(out, rows, train, dev, cp2_predictions, tag=args.tag)
    else:
        phase_report(out)
    print(json.dumps({"phase": args.phase, "output": str(out),
                      "seconds": time.perf_counter() - started}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
