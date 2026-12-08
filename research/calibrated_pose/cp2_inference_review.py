"""Inference-only CP2 hip-factor matrix and reliability failure autopsy.

Historical receipts, predictions and weights are immutable inputs. This module
does no fitting of network parameters and writes only into a fresh audit dir.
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

from azimuth.body import BodyModel
from azimuth.fit import optimize
from calibrated_pose.cp2 import apply_predictions
from calibrated_pose.cp2_report import raw_rows
from calibrated_pose.cp2_run import (
    ROOT, TEMPLATE, case_data, load_roster, score_case, sha,
)
from calibrated_pose.eval26 import observation_layer, score
from calibrated_pose.features import torso_frame
from video_guided_pose.assets.roundtrip import forward
from video_guided_pose.geometry.coarse import initial_pose, triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES

SOURCE = ROOT / "outputs/local_audit/l6-cp2-20261207T145700Z"
EXPECTED_WEIGHT = "f2faaac3a673761c54e87e25b813db6217aaa1cc076ff870b77265bd80eaca0b"
EXPECTED_PROTOCOL = "202324ec8908b6b18c7ff19dc03f8b408ddb8513727a7d14f618e7a729b22120"
ZERO = np.zeros((3, 12, 3), dtype=float)
ARMS = ("Raw_A", "Calib_Offset_Only", "Calib_Weight_Only", "Calib_Full")


def quantiles(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    return {"min": float(np.min(a)), "p05": float(np.percentile(a, 5)),
            "median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)), "mean": float(np.mean(a))}


def reliability_summary(raw, final, valid):
    raw, final, valid = np.asarray(raw), np.asarray(final), np.asarray(valid, dtype=bool)
    if raw.shape != final.shape or raw.shape != valid.shape:
        raise ValueError("reliability arrays and validity mask must match")
    raw_valid, final_valid = raw[valid], final[valid]
    ratio = np.divide(final_valid, raw_valid, out=np.zeros_like(final_valid, dtype=float),
                      where=raw_valid > 0)
    return {"valid_slots": int(valid.sum()), "raw": quantiles(raw_valid),
            "final": quantiles(final_valid), "ratio": quantiles(ratio),
            "final_lt_0_1": int((final_valid < .1).sum()),
            "final_lt_0_2": int((final_valid < .2).sum()),
            "ratio_lt_0_5": int((ratio < .5).sum()),
            "ratio_gt_1_25": int((ratio > 1.25).sum())}


def paired_matrix(arms, case_ids):
    """Equal weight per pose; reject missing, duplicate or extra case receipts."""
    expected = set(case_ids)
    result = {}
    for arm, rows in arms.items():
        got = [r["case"] for r in rows]
        if len(got) != len(expected) or set(got) != expected:
            raise ValueError(f"{arm}: denominator mismatch")
        record = {"cases": len(rows)}
        for stage, prefix in (("g1", "g1"), ("contour", "contour")):
            scored = [r[stage] for r in rows if r.get(stage) is not None]
            record[f"{prefix}_completed"] = len(scored)
            for field, label in (("pelvis_mm", "pelvis"),
                                 ("joints21_root_relative_mm", "relative21"),
                                 ("mpjpe55_mm", "absolute55")):
                values = [float(r[field]) for r in scored]
                record[f"{prefix}_{label}_median_mm"] = (
                    float(statistics.median(values)) if values else None)
                record[f"{prefix}_{label}_mean_mm"] = (
                    float(statistics.mean(values)) if values else None)
        record["failures"] = [{"case": r["case"], "reason": r.get("failure")}
                              for r in rows if r.get("g1") is None or r.get("contour") is None]
        result[arm] = record
    return result


def selected_predictions():
    with (SOURCE / "predictions/predictions.pkl").open("rb") as handle:
        preds = pickle.load(handle)  # trusted local CP2 artifact, verified by input hash
    selected = json.loads((SOURCE / "selection.json").read_text(encoding="utf-8"))["selected_step"]
    rows = load_roster()
    learned = {r["pose_id"]: (preds["oof"][selected][r["pose_id"]]
                              if r["split"] == "train" else preds["development"][r["pose_id"]])
               for r in rows}
    return rows, learned, selected


def frozen_receipts(rows, selected):
    raw = {r["case"]: r for r in raw_rows(SOURCE)}
    full_hip1 = {r["case"]: r for r in json.loads(
        (SOURCE / "hip-ablation.json").read_text(encoding="utf-8"))["receipts"]
                 if r["arm"] == "Calib_Full_Hip1"}
    ledger = [json.loads(line) for line in (SOURCE / "score_results.jsonl").read_text(
        encoding="utf-8").splitlines()]
    old = {}
    for r in rows:
        case = r["pose_id"]
        scope = "oof_selected" if r["split"] == "train" else "development"
        for arm in ARMS[1:]:
            hits = [x for x in ledger if x["case"] == case and x["arm"] == arm
                    and x["scope"] == scope and x["checkpoint"] == selected]
            if len(hits) != 1:
                raise ValueError(f"historical CP2 receipt missing/duplicated: {case}/{arm}")
            old[(case, arm)] = hits[0]
    if set(raw) != {r["pose_id"] for r in rows} or set(full_hip1) != set(raw):
        raise ValueError("historical CP1/CP2 case denominator mismatch")
    return raw, old, full_hip1


def updated_contract(row, prediction, arm):
    _, original = case_data(row)
    frames = [torso_frame(original.uv_px[v], original.valid[v]) for v in range(3)]
    return original, apply_predictions(original, frames, prediction,
        offset=arm in ("Calib_Offset_Only", "Calib_Full"),
        weight=arm in ("Calib_Weight_Only", "Calib_Full"))


def bench_diagnostic(row, learned, raw, old, hip1, out):
    from calibrated_pose.cp2_run import case_data
    from video_guided_pose.observations.keypoints import JOINT_IDS
    with np.load(SOURCE / "training_labels" / f"{row['pose_id']}.npz") as data:
        ref = data["reference_uv"]
    with np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz") as data:
        truth = dict(data)
    predictions = {arm: ZERO if arm == "Raw_A" else learned for arm in ARMS}
    outputs = {}
    body = BodyModel(TEMPLATE)
    for hip in (.12, 1.0):
        for arm in ARMS:
            original, contract = updated_contract(row, predictions[arm], arm)
            tri = triangulate(list(contract.cameras), contract.uv_px,
                              contract.final_reliability, contract.effective_valid())
            q, t = initial_pose(body, tri)
            joint_fit = None
            if q is not None:
                initial = forward(body, q, t, np.eye(4))
                initial_metrics = score(initial["joints"], truth)
                targets = contract.fitting_targets(tri)
                if hip == 1.0:
                    hip_ids = [JOINT_IDS[6], JOINT_IDS[7]]
                    chosen = np.isin(targets.joint_indices, hip_ids)
                    targets.weights[chosen] *= 1 / .12
                fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                                         mode="image_only")
                geom = forward(body, fitted.numpy(), shift.numpy(), np.eye(4))
                joints = np.asarray(geom["joints"])
                delta = (joints - truth["joints"]) * 1000
                joint_fit = {"aggregate": score(joints, truth),
                             "initial_aggregate": initial_metrics,
                             "initial_root_m": np.asarray(t).tolist(),
                             "fitted_root_m": shift.numpy().tolist(),
                             "initial_root_axis_angle_rad": np.asarray(q[0]).tolist(),
                             "fitted_root_axis_angle_rad": fitted.numpy()[0].tolist(),
                             "target_weight_sum": float(np.asarray(targets.weights).sum()),
                             "absolute_mm": np.linalg.norm(delta, axis=1).tolist(),
                             "root_relative_mm": np.linalg.norm(delta - delta[0], axis=1).tolist()}
            joint_rows = []
            for j, name in enumerate(POINT_NAMES):
                item = tri[name]
                views = []
                for v, cam in enumerate(contract.cameras):
                    if not original.valid[v, j]:
                        continue
                    views.append({"view": cam.id,
                                  "raw_error_px": float(np.linalg.norm(original.uv_px[v, j] - ref[v, j])),
                                  "updated_error_px": float(np.linalg.norm(contract.uv_px[v, j] - ref[v, j])),
                                  "raw_confidence": float(original.raw_confidence[v, j]),
                                  "final_reliability": float(contract.final_reliability[v, j]),
                                  "weight_ratio": float(contract.final_reliability[v, j] /
                                                        original.raw_confidence[v, j])})
                gt = truth["joints"][JOINT_IDS[j]]
                joint_rows.append({"joint": name, "views": views,
                                   "3d_error_mm": None if item["point_m"] is None else float(
                                       np.linalg.norm(np.asarray(item["point_m"]) - gt) * 1000),
                                   "support": item["support"], "parallax_deg": item["parallax_deg"],
                                   "rmse_px": item.get("rmse_px")})
            key = f"{arm}@{hip}"
            outputs[key] = {"joints": joint_rows, "g1": joint_fit,
                            "triangulation": observation_layer(tri, truth),
                            "reliability": reliability_summary(original.raw_confidence,
                                                               contract.final_reliability,
                                                               original.valid)}
    return outputs


def bench_cross(row, learned):
    """Cross frozen triangulation and fit weights with the same corrected pixels.

    This isolates support-pair selection from the downstream image-fit weights;
    scoring geometry is passed only to ``score``, never to the optimizer.
    """
    with np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz") as data:
        truth = dict(data)
    _, offsets = updated_contract(row, learned, "Calib_Offset_Only")
    _, full = updated_contract(row, learned, "Calib_Full")
    body = BodyModel(TEMPLATE)
    out = {}
    for tri_name, tri_contract in (("raw", offsets), ("learned", full)):
        results = triangulate(list(tri_contract.cameras), tri_contract.uv_px,
                              tri_contract.final_reliability, tri_contract.effective_valid())
        for fit_name, fit_contract in (("raw", offsets), ("learned", full)):
            q, t = initial_pose(body, results)
            if q is None:
                out[f"tri={tri_name},fit={fit_name}"] = {"failure": "initial_pose"}
                continue
            targets = fit_contract.fitting_targets(results)
            fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                                     mode="image_only")
            geom = forward(body, fitted.numpy(), shift.numpy(), np.eye(4))
            out[f"tri={tri_name},fit={fit_name}"] = {
                "g1": score(geom["joints"], truth),
                "root_m": shift.numpy().tolist(),
                "root_axis_angle_rad": fitted.numpy()[0].tolist(),
                "right_shoulder_support": results["right_shoulder"]["support"],
            }
    return out


def run(output):
    if output.exists():
        raise FileExistsError("use a fresh independent audit directory")
    if sha(SOURCE / "weights/final-selected.pt") != EXPECTED_WEIGHT:
        raise ValueError("frozen weight SHA differs")
    if sha(SOURCE / "protocol_cp2.json") != EXPECTED_PROTOCOL:
        raise ValueError("frozen protocol SHA differs")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    rows, learned, selected = selected_predictions()
    raw, old, full1 = frozen_receipts(rows, selected)
    output.mkdir(parents=True)
    started = time.perf_counter()
    input_hashes = {str(p): sha(p) for p in (
        SOURCE / "weights/final-selected.pt", SOURCE / "protocol_cp2.json",
        SOURCE / "predictions/predictions.pkl", SOURCE / "hip-ablation.json",
        SOURCE / "score_results.jsonl", SOURCE / "selection.json",
        ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json",
        Path(__file__), ROOT / "research/calibrated_pose/cp2_run.py")}
    (output / "input-hashes.json").write_text(json.dumps(input_hashes, indent=2), encoding="utf-8")
    ledger = output / "hip1-new-results.jsonl"
    new = {}
    for row in rows:
        case = row["pose_id"]
        for arm, pred in (("Raw_A", ZERO), ("Calib_Offset_Only", learned[case])):
            tic = time.perf_counter()
            receipt = score_case(row, pred, arm, SOURCE, hip_factor=1.0)
            receipt["seconds"] = time.perf_counter() - tic
            with ledger.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, default=float) + "\n")
            new[(case, arm)] = receipt
            print(json.dumps({"case": case, "arm": arm, "seconds": round(receipt["seconds"], 1),
                              "failure": receipt["failure"]}), flush=True)
    buckets = {}
    per_case = []
    for split in ("train", "validation"):
        cases = [r["pose_id"] for r in rows if r["split"] == split]
        arms = {
            "Raw_A (0.12)": [raw[c] for c in cases],
            "Calib_Offset_Only (0.12)": [old[(c, "Calib_Offset_Only")] for c in cases],
            "Calib_Weight_Only (0.12)": [old[(c, "Calib_Weight_Only")] for c in cases],
            "Calib_Full (0.12)": [old[(c, "Calib_Full")] for c in cases],
            "Raw_A (1.0)": [new[(c, "Raw_A")] for c in cases],
            "Calib_Offset_Only (1.0)": [new[(c, "Calib_Offset_Only")] for c in cases],
            "Calib_Full (1.0)": [full1[c] for c in cases],
        }
        buckets[split] = paired_matrix(arms, cases)
        for arm, items in arms.items():
            for item in items:
                per_case.append({"split": split, "case": item["case"], "arm": arm,
                    "g1_pelvis_mm": item["g1"]["pelvis_mm"] if item["g1"] else None,
                    "g1_relative21_mm": item["g1"]["joints21_root_relative_mm"] if item["g1"] else None,
                    "contour_pelvis_mm": item["contour"]["pelvis_mm"] if item["contour"] else None,
                    "contour_relative21_mm": item["contour"]["joints21_root_relative_mm"] if item["contour"] else None,
                    "failure": item.get("failure")})
    with (output / "per-case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader(); writer.writerows(per_case)
    (output / "matrix.json").write_text(json.dumps(buckets, indent=2), encoding="utf-8")
    reliability = {}
    aggregate_raw, aggregate_final, aggregate_valid = [], [], []
    for row in rows:
        case = row["pose_id"]
        original, updated = updated_contract(row, learned[case], "Calib_Weight_Only")
        case_summary = reliability_summary(original.raw_confidence, updated.final_reliability,
                                           original.valid)
        rel = old[(case, "Calib_Weight_Only")]["g1"]
        base = raw[case]["g1"]
        case_summary["g1_pelvis_change_mm"] = (rel["pelvis_mm"] - base["pelvis_mm"]
                                                 if rel and base else None)
        case_summary["g1_relative21_change_mm"] = (
            rel["joints21_root_relative_mm"] - base["joints21_root_relative_mm"]
            if rel and base else None)
        reliability[case] = case_summary
        aggregate_raw.extend(original.raw_confidence[original.valid].tolist())
        aggregate_final.extend(updated.final_reliability[original.valid].tolist())
        aggregate_valid.extend([True] * int(original.valid.sum()))
    reliability["_aggregate"] = reliability_summary(np.asarray(aggregate_raw),
                                                     np.asarray(aggregate_final),
                                                     np.asarray(aggregate_valid))
    (output / "reliability.json").write_text(json.dumps(reliability, indent=2), encoding="utf-8")
    bench = next(r for r in rows if r["pose_id"] == "manual_bench_03")
    detailed = bench_diagnostic(bench, learned[bench["pose_id"]], raw, old, full1, output)
    (output / "manual-bench-03.json").write_text(json.dumps(detailed, indent=2), encoding="utf-8")
    cross = bench_cross(bench, learned[bench["pose_id"]])
    (output / "manual-bench-cross.json").write_text(json.dumps(cross, indent=2), encoding="utf-8")
    metadata = {"selected_step": selected, "weight_sha256": EXPECTED_WEIGHT,
                "protocol_sha256": EXPECTED_PROTOCOL, "new_fits": len(new),
                "bench_joint_fits": len(detailed), "bench_cross_fits": len(cross),
                "training_updates": 0,
                "elapsed_seconds": time.perf_counter() - started}
    (output / "verification.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"complete": str(output), **metadata}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.output.resolve())


if __name__ == "__main__":
    main()
