"""Measure first-pose errors after the runtime-only predictions are sealed."""

import csv
import numpy as np

from azimuth.body import load_pose
from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..camera.track import camera_from_record
from ..dataset.contracts import HOLDOUT_IDS, check_hash, load_supervision
from ..geometry.pilot import lean_degrees
from ..observations.keypoints import JOINT_IDS


def measurements(joints, vertices, label, cameras):
    gt = label["joints"]
    delta = (joints-gt)*1000.
    errors = np.linalg.norm(delta, axis=1)
    metrics = dict(pelvis_dx_mm=float(delta[0, 0]), pelvis_dy_mm=float(delta[0, 1]), pelvis_dz_mm=float(delta[0, 2]),
                   pelvis_mm=float(errors[0]), mpjpe12_mm=float(errors[JOINT_IDS].mean()),
                   mpjpe55_mm=float(errors.mean()), root_relative55_mm=float(np.linalg.norm(delta-delta[0], axis=1).mean()),
                   pve_mm=float(np.linalg.norm(vertices-label["vertices"], axis=1).mean()*1000.),
                   left_wrist_mm=float(errors[20]), right_wrist_mm=float(errors[21]),
                   left_ankle_mm=float(errors[7]), right_ankle_mm=float(errors[8]),
                   lean_deg=lean_degrees(joints), truth_lean_deg=lean_degrees(gt))
    for i, row in enumerate(cameras, 4):
        camera = camera_from_record(row)
        uv, depth = map(np.asarray, zip(*(camera.project(j) for j in joints[JOINT_IDS]), strict=True))
        valid = label["visible"][i] & (depth > .04)
        errors_px = np.linalg.norm(uv[valid]-label["uv_px"][i, valid], axis=-1)
        metrics[f"{row['id']}_px"] = float(errors_px.mean()) if len(errors_px) else None
        metrics[f"{row['id']}_count"] = int(valid.sum())
    return metrics


def progress_gate(rows):
    base = {row["pose_id"]: row for row in rows if row["arm"] == "G1" and row["split"] == "train_seen"}
    learned = {row["pose_id"]: row for row in rows if row["arm"] == "N1" and row["split"] == "train_seen"}
    complete = len(base) == 4 and set(base) == set(learned)
    results = {}
    if complete:
        for key in ("pelvis_mm", "mpjpe55_mm", "pve_mm"):
            before = float(np.median([base[pose][key] for pose in base]))
            after = float(np.median([learned[pose][key] for pose in base]))
            limit = 1. if before <= 1. else .9 * before
            results[key] = dict(g1=before, n1=after, maximum=limit, pass_gate=after <= limit)
    improved = sum(learned[pose]["mpjpe55_mm"] < base[pose]["mpjpe55_mm"] for pose in base) if complete else 0
    return dict(pass_gate=complete and improved >= 3 and all(r["pass_gate"] for r in results.values()),
                improved_mpjpe55_count=improved, train_count=len(base), matched_count=len(set(base) & set(learned)),
                medians=results)


def evaluate(dataset, predictions, zero, output, physics=None):
    output.mkdir(parents=True, exist_ok=False)
    read = read_json(dataset / "manifest.json")
    check_hash(dataset / "split.json", read["split_sha256"])
    cases = read_json(dataset / "split.json")["cases"]
    physical = read_json(physics)["rows"] if physics else {}
    rows = []
    for case in cases:
        ident, split = case["pose_id"], case["split"]
        base = dataset / "runtime" / ident / "g1"
        label_meta, label = load_supervision(dataset / "supervision" / ident / "supervision.json", ident, split)
        if list(r["id"] for r in label_meta["frames"][4:]) != list(HOLDOUT_IDS):
            raise ValueError("Unexpected score-only frame order")
        if case["fit_status"] != "fit":
            rows.append(dict(pose_id=ident, split=split, arm="G1", status=case["fit_status"]))
            continue
        base_pose = load_pose(base / "coarse_pose.npz")
        by_arm = (("G1", base / "coarse_geometry.npz", None),
                  ("N0", zero / ident / "geometry.npz", zero / ident / "prediction.json"),
                  ("N1", predictions / ident / "geometry.npz", predictions / ident / "prediction.json"))
        for arm, path, receipt in by_arm:
            if receipt is not None and not receipt.is_file():
                rows.append(dict(pose_id=ident, split=split, arm=arm, status="missing_prediction"))
                continue
            run = read_json(receipt) if receipt is not None else {}
            if receipt is not None:
                check_hash(path, run["geometry_sha256"])
                check_hash(receipt.parent / "pose.npz", run["pose_sha256"])
                if run["pose_id"] != ident or sha256(base / "coarse_pose.npz") != run["g1_sha256"]:
                    raise ValueError("Pose prediction was not made with the same G1 inputs")
                if arm == "N0":
                    replay = load_pose(receipt.parent / "pose.npz")
                    if not all(np.array_equal(left, right) for left, right in zip(base_pose, replay, strict=True)):
                        raise ValueError("Zero step no longer equals G1")
            with np.load(path, allow_pickle=False) as mesh:
                scores = measurements(mesh["joints"], mesh["vertices"], label, label_meta["frames"][4:])
            controls = physical.get(ident, {}).get(arm, {})
            rows.append(dict(pose_id=ident, split=split, arm=arm, status="scored", **scores,
                             **controls, prediction_seconds=run.get("seconds")))
        base_row = next((r for r in rows if r["pose_id"] == ident and r["arm"] == "G1"), None)
        zero_row = next((r for r in rows if r["pose_id"] == ident and r["arm"] == "N0"), None)
        if zero_row and zero_row["status"] == "scored":
            for key in ("pelvis_mm", "mpjpe55_mm", "pve_mm"):
                if abs(base_row[key] - zero_row[key]) > .001:
                    raise ValueError("Zero pose mesh changed relative to the frozen G1 result")
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (output / "per_pose.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    raw = dict(status="evaluated", score_only_views=list(HOLDOUT_IDS), rows=rows,
               connection_gate=progress_gate([r for r in rows if r["status"] == "scored"]))
    write_json(output / "evaluation.json", raw)
    return raw
