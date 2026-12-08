"""One preregistered fixed-support, fidelity-regularized CP2 short experiment."""

from __future__ import annotations

import argparse
import hashlib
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
from azimuth.silhouette import SilhouetteFitter
from calibrated_pose.cp2_fidelity import (
    apply_fidelity_offsets, refit_or_raw, select_checkpoint, train_one,
)
from calibrated_pose.cp2_inference_review import SOURCE as CP2, frozen_receipts
from calibrated_pose.cp2_report import summarize
from calibrated_pose.cp2_run import (
    ROOT, TEMPLATE, case_data, load_arrays, load_roster, predict, sha,
)
from calibrated_pose.eval26 import load_masks, load_runtime, observation_layer, score
from calibrated_pose.features import torso_frame
from video_guided_pose.assets.roundtrip import forward
from video_guided_pose.dataset.l5_contract import surface_regions
from video_guided_pose.geometry.coarse import initial_pose, triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES

EXPECTED_PROTOCOL = "5d05d6113ea9973a0ffc98659f789c41eedf382736673a5a6d94e1792bb544e2"
CHECKPOINTS = (0, 50, 150)


def verify_inputs(out):
    protocol = out / "protocol_cp2_fid.json"
    if sha(protocol) != EXPECTED_PROTOCOL:
        raise ValueError("fidelity protocol SHA changed")
    config = json.loads(protocol.read_text(encoding="utf-8"))
    rows = load_roster()
    ids = [x for fold in config["folds"].values() for x in fold]
    train_ids = {row["pose_id"] for row in rows if row["split"] == "train"}
    if len(rows) != 26 or len(train_ids) != 20 or len(ids) != 20 or set(ids) != train_ids:
        raise ValueError("roster does not match registered folds and denominator")
    if sha(ROOT / "outputs/local_audit/l5-launch-acceptance-20261206T174212Z/roster/dataset.json") != config["roster_sha256"]:
        raise ValueError("roster hash changed")
    if sha(CP2 / "protocol_cp2.json") != config["cp2_protocol_sha256"]:
        raise ValueError("sealed CP2 protocol changed")
    return config, rows


def score_fixed_case(row, prediction, *, hip_factor=.12, contour=False):
    """Score one runtime-only prediction; truth is opened for scoring only."""
    case_dir, original = case_data(row)
    frames = [torso_frame(original.uv_px[v], original.valid[v]) for v in range(3)]
    updated = apply_fidelity_offsets(original, frames, prediction)
    raw = triangulate(list(original.cameras), original.uv_px,
                      original.final_reliability, original.effective_valid())
    tri = refit_or_raw(original.cameras, original.uv_px, updated.uv_px,
                       original.raw_confidence, original.valid, raw, POINT_NAMES)
    with np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz") as data:
        truth = dict(data)
    with np.load(CP2 / "training_labels" / f"{row['pose_id']}.npz") as data:
        ref = data["reference_uv"]
    delta = np.linalg.norm(updated.uv_px - ref, axis=-1)
    valid = updated.valid & np.isfinite(delta)
    layer2d = {"mean_px": float(np.mean(delta[valid])),
               "median_px": float(np.median(delta[valid])),
               "hip_mean_px": float(np.mean(delta[:, 6:8][valid[:, 6:8]])),
               "hip_median_px": float(np.median(delta[:, 6:8][valid[:, 6:8]]))}
    bad_support = [name for name in POINT_NAMES if raw[name]["support"] and
                   raw[name]["support"] != tri[name]["support"]]
    receipt = {"case": row["pose_id"], "split": row["split"],
               "arm": "Fidelity_FixedSupport", "hip_factor": hip_factor,
               "observation_2d": layer2d, "triangulation": observation_layer(tri, truth),
               "support_changes": bad_support,
               "fixed_residual_gt9": sum((tri[name].get("max_support_residual_px") or 0) > 9
                                         for name in POINT_NAMES),
               "g1": None, "contour": None, "failure": None}
    try:
        body = BodyModel(TEMPLATE)
        q, t = initial_pose(body, tri)
        if q is None:
            receipt["failure"] = "initial_pose"
            return receipt
        targets = updated.fitting_targets(tri)
        if hip_factor == 1.0:
            ids = [JOINT_IDS[6], JOINT_IDS[7]]
            mask = np.isin(targets.joint_indices, ids)
            targets.weights[mask] *= 1 / .12
        fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                                 mode="image_only")
        q, t = fitted.numpy(), shift.numpy()
        geom = forward(body, q, t, np.eye(4))
        receipt["g1"] = score(geom["joints"], truth)
        if contour:
            runtime = load_runtime(case_dir)
            masks = load_masks(case_dir, updated.cameras, runtime.get("quality", {}))
            cad = surface_regions(Path(runtime["inputs"]["cad"]),
                                  Path(runtime["inputs"]["surfaces"]))[:2]
            if masks:
                fitter = SilhouetteFitter([c for c in updated.cameras if c.id in masks],
                                          masks, body.faces, cad_mesh=cad)
                final, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                                        silhouette=fitter, silhouette_weight=1.0,
                                        silhouette_only=True)
                geom = forward(body, final.numpy(), shift.numpy(), np.eye(4))
                receipt["contour"] = score(geom["joints"], truth)
            else:
                receipt["contour"] = receipt["g1"]
    except (ValueError, RuntimeError, FloatingPointError) as error:
        receipt["failure"] = f"{type(error).__name__}: {error}"
    return receipt


def append_line(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, default=float) + "\n")


def train_and_select(out, config, rows):
    train_rows = [r for r in rows if r["split"] == "train"]
    all_ids = {r["pose_id"] for r in train_rows}
    x, y, mask, names, _ = load_arrays(CP2, train_rows)
    weight_dir = out / "weights"
    weight_dir.mkdir(exist_ok=False)
    predictions = {step: {} for step in CHECKPOINTS}
    trace = {}
    for fold in range(5):
        held = config["folds"][str(fold)]
        states, steps = train_one(x, y, mask, names, all_ids - set(held), steps=150, seed=1701)
        trace[str(fold)] = steps
        for step in CHECKPOINTS:
            torch.save(states[step], weight_dir / f"fold{fold}-step{step}.pt")
            for case in held:
                with np.load(CP2 / "runtime_features" / f"{case}.npz") as data:
                    features = data["features"]
                predictions[step][case] = predict(states[step],
                    features.reshape(-1, 26)).reshape(3, 12, 3)
        print(json.dumps({"trained_fold": fold, "held": held}), flush=True)
    (out / "train-trace.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    with (out / "oof-predictions.pkl").open("wb") as handle:
        pickle.dump(predictions, handle)
    raw, _, _ = frozen_receipts(rows, selected=300)
    raw_pelvis = statistics.median(raw[c]["g1"]["pelvis_mm"] for c in all_ids)
    raw_rel = statistics.median(raw[c]["g1"]["joints21_root_relative_mm"] for c in all_ids)
    ledger = out / "oof-g1.jsonl"
    by_step = {0: [raw[c] for c in all_ids]}
    for step in (50, 150):
        by_step[step] = []
        for row in train_rows:
            tic = time.perf_counter()
            record = score_fixed_case(row, predictions[step][row["pose_id"]],
                                      hip_factor=.12, contour=False)
            record.update(checkpoint=step, seconds=time.perf_counter() - tic)
            by_step[step].append(record)
            append_line(ledger, record)
            print(json.dumps({"oof": row["pose_id"], "step": step,
                              "failure": record["failure"]}), flush=True)
    curve = {}
    for step, items in by_step.items():
        g1 = [r["g1"] for r in items if r["g1"]]
        regressions = [(r["g1"]["joints21_root_relative_mm"] -
                        raw[r["case"]]["g1"]["joints21_root_relative_mm"])
                       for r in items if r["g1"]]
        curve[step] = {"completed": len(g1),
                       "pelvis_median": statistics.median(x["pelvis_mm"] for x in g1) if g1 else None,
                       "relative21_median": statistics.median(x["joints21_root_relative_mm"] for x in g1) if g1 else None,
                       "max_relative21_regression": max(regressions) if regressions else None,
                       "2d_mean_px": statistics.mean(r["observation_2d"]["mean_px"] for r in items)}
    selected = select_checkpoint(curve, raw_pelvis, raw_rel)
    final, final_trace = train_one(x, y, mask, names, all_ids, steps=selected, seed=1701)
    final_weight = weight_dir / "final-selected.pt"
    torch.save(final[selected], final_weight)
    selection = {"selected_step": selected, "curve": curve,
                 "final_trace": final_trace, "final_sha256": sha(final_weight),
                 "selection_uses": "20 training source-family OOF G1 only"}
    (out / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps({"selection": selection}), flush=True)


def final_score(out, config, rows):
    if (out / "selected-results.jsonl").exists():
        raise FileExistsError("selected results already exist; preserve one-shot evaluation")
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    selected = selection["selected_step"]
    with (out / "oof-predictions.pkl").open("rb") as handle:
        oof = pickle.load(handle)[selected]  # self-produced local artifact
    state = torch.load(out / "weights/final-selected.pt", map_location="cpu", weights_only=True)
    predictions = {}
    ledger = out / "selected-results.jsonl"
    for row in rows:
        case = row["pose_id"]
        if row["split"] == "train":
            pred = oof[case]
        else:
            with np.load(CP2 / "runtime_features" / f"{case}.npz") as data:
                feat = data["features"]
            pred = predict(state, feat.reshape(-1, 26)).reshape(3, 12, 3)
        predictions[case] = pred
        for hip in (.12, 1.0):
            tic = time.perf_counter()
            receipt = score_fixed_case(row, pred, hip_factor=hip, contour=True)
            receipt["seconds"] = time.perf_counter() - tic
            append_line(ledger, receipt)
            print(json.dumps({"selected_case": case, "hip": hip,
                              "failure": receipt["failure"]}), flush=True)
    with (out / "selected-predictions.pkl").open("wb") as handle:
        pickle.dump(predictions, handle)


def report(out, config, rows):
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    raw, old, full1 = frozen_receipts(rows, selected=300)
    chosen = [json.loads(line) for line in (out / "selected-results.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if len(chosen) != 52:
        raise ValueError(f"expected 52 selected receipts, got {len(chosen)}")
    new = {(r["case"], r["hip_factor"]): r for r in chosen}
    if len(new) != 52:
        raise ValueError("duplicate selected case or hip")
    buckets, per_case = {}, []
    for split in ("train", "validation"):
        cases = [r["pose_id"] for r in rows if r["split"] == split]
        sources = {
            "Raw_A (0.12)": [raw[c] for c in cases],
            "Old_Calib_Full (0.12)": [old[(c, "Calib_Full")] for c in cases],
            "Old_Calib_Full (1.0)": [full1[c] for c in cases],
            "Fidelity_FixedSupport (0.12)": [new[(c, .12)] for c in cases],
            "Fidelity_FixedSupport (1.0)": [new[(c, 1.0)] for c in cases],
        }
        buckets[split] = {arm: summarize(items) for arm, items in sources.items()}
        for arm, items in sources.items():
            changes = [(item["contour"]["joints21_root_relative_mm"] -
                        raw[item["case"]]["contour"]["joints21_root_relative_mm"])
                       for item in items if item["contour"] and raw[item["case"]]["contour"]]
            buckets[split][arm]["relative21_improved_count"] = sum(x < 0 for x in changes)
            buckets[split][arm]["relative21_regressed_count"] = sum(x > 0 for x in changes)
            buckets[split][arm]["max_relative21_regression_mm"] = max(changes) if changes else None
            for item in items:
                per_case.append({"split": split, "case": item["case"], "arm": arm,
                    "2d_mean_px": item["observation_2d"]["mean_px"],
                    "3d_restored": item["triangulation"]["restored"],
                    "3d_bad": item["triangulation"]["missing_or_gt_100mm"],
                    "g1_pelvis_mm": None if not item["g1"] else item["g1"]["pelvis_mm"],
                    "g1_relative21_mm": None if not item["g1"] else item["g1"]["joints21_root_relative_mm"],
                    "contour_pelvis_mm": None if not item["contour"] else item["contour"]["pelvis_mm"],
                    "contour_relative21_mm": None if not item["contour"] else item["contour"]["joints21_root_relative_mm"],
                    "failure": item.get("failure")})
    (out / "scorecard.json").write_text(json.dumps(buckets, indent=2), encoding="utf-8")
    import csv
    with (out / "per-case.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_case[0]))
        writer.writeheader(); writer.writerows(per_case)
    sel = buckets["train"]["Fidelity_FixedSupport (0.12)"]
    dev = buckets["validation"]["Fidelity_FixedSupport (0.12)"]
    def improves(a, b, metric):
        return a[metric] <= .95 * b[metric]
    def eligible(a, b, n):
        return (a["g1_completed"] == n and a["contour_completed"] == n and
            improves(a, b, "contour_pelvis_median_mm") and
            improves(a, b, "contour_relative21_median_mm") and
            a["contour_absolute55_median_mm"] <= b["contour_absolute55_median_mm"] and
            a["max_relative21_regression_mm"] <= 20)
    promotion = eligible(sel, buckets["train"]["Raw_A (0.12)"], 20) and eligible(
        dev, buckets["validation"]["Raw_A (0.12)"], 6)
    summary = {"protocol_sha256": EXPECTED_PROTOCOL, "selected_step": selection["selected_step"],
               "final_weight_sha256": selection["final_sha256"],
               "promotion_gate_pass": bool(promotion), "training_updates_per_fold": 150,
               "total_fold_updates": 750, "final20_updates": selection["selected_step"],
               "denominators": {"train_oof": 20, "development": 6},
               "manual_bench_03": {str(hip): new[("manual_bench_03", hip)]["g1"]
                   for hip in (.12, 1.0)}}
    (out / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("train", "score", "report"))
    args = parser.parse_args()
    out = args.output.resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    config, rows = verify_inputs(out)
    if args.phase == "train":
        train_and_select(out, config, rows)
    elif args.phase == "score":
        final_score(out, config, rows)
    else:
        report(out, config, rows)


if __name__ == "__main__":
    main()
