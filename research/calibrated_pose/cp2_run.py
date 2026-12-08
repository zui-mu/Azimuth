"""Preregistered grouped training and four-layer checkpoint-2 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from azimuth.body import BodyModel
from calibrated_pose.contract import ObservationContract
from calibrated_pose.cp2 import (
    SharedCalibrator, apply_predictions, group_folds, runtime_features,
    simple_offset, supervised_targets, train_model,
)
from calibrated_pose.eval26 import (
    ROOT, RUN, load_masks, load_roster, load_runtime, observation_layer,
    run_contour, score,
)
from video_guided_pose.assets.roundtrip import forward
from video_guided_pose.dataset.l5_contract import surface_regions
from video_guided_pose.geometry.coarse import initial_pose, triangulate
from video_guided_pose.observations.keypoints import JOINT_IDS, load_observations
from azimuth.fit import optimize

TEMPLATE = Path("E:/Coding/personal/Azimuth/model/characters/smplx_neutral/SMPLX_NEUTRAL.npz")
CHECKPOINTS = (0, 50, 150, 300)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_protocol(protocol):
    folds = protocol["folds"]
    ids = [pose for fold in folds.values() for pose in fold]
    if len(ids) != protocol["training_poses"] or len(ids) != len(set(ids)):
        raise ValueError("protocol folds overlap or omit a training case")
    return True


def choose_step(curves):
    return min(curves, key=lambda step: (curves[step]["oof_mean_px"], step))


def read_protocol(out):
    path = out / "protocol_cp2.json"
    digest = (out / "protocol_cp2.sha256").read_text().split()[0]
    if sha(path) != digest:
        raise ValueError("preregistered protocol hash mismatch")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(protocol)
    return protocol


def case_data(row):
    case_dir = RUN / row["pose_id"]
    cameras, uv, conf, valid = load_observations(
        case_dir / "observations/observations.json", expected_views=3)
    return case_dir, ObservationContract.identity(cameras, uv, conf, valid)


def compile_dataset(out, protocol):
    """Runtime features are completed before opening any scoring geometry."""
    runtime_dir, labels_dir = out / "runtime_features", out / "training_labels"
    runtime_dir.mkdir(exist_ok=True)
    labels_dir.mkdir(exist_ok=True)
    rows = load_roster()
    assert len(rows) == 26
    cad_cache = {}
    receipt = []
    for row in rows:
        case = row["pose_id"]
        case_dir, contract = case_data(row)
        runtime = load_runtime(case_dir)
        cad_path = runtime["inputs"]["cad"]
        if cad_path not in cad_cache:
            cad_cache[cad_path] = surface_regions(Path(cad_path),
                Path(runtime["inputs"]["surfaces"]))[:2]
        features, frames, raw = runtime_features(contract, *cad_cache[cad_path])
        runtime_path = runtime_dir / f"{case}.npz"
        np.savez_compressed(runtime_path, features=features, valid=contract.valid,
                            raw_uv=contract.uv_px, raw_confidence=contract.raw_confidence)
        # The reference is opened only after the runtime feature file is sealed.
        truth_path = Path(row["case_dir"]) / "scoring/truth_geometry.npz"
        with np.load(truth_path, allow_pickle=False) as arrays:
            joints = arrays["joints"]
        targets, masks, errors, capped, ref_uv = supervised_targets(
            contract, frames, joints, JOINT_IDS)
        label_path = labels_dir / f"{case}.npz"
        np.savez_compressed(label_path, target=targets, mask=masks,
                            pixel_error=errors, reference_uv=ref_uv)
        receipt.append({"case": case, "split": row["split"], "source_family": row["source_family"],
                        "runtime_features_sha256": sha(runtime_path), "labels_sha256": sha(label_path),
                        "observations_sha256": sha(case_dir / "observations/observations.json"),
                        "truth_sha256": sha(truth_path),
                        "supervised_slots": int(masks[..., 2].sum()),
                        "supervised_vertical": int(masks[..., 0].sum()),
                        "supervised_lateral": int(masks[..., 1].sum()),
                        "offset_capped": capped})
        print(json.dumps({"compiled": case, "supervised": receipt[-1]["supervised_slots"]}), flush=True)
    (out / "compilation.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def load_arrays(out, rows):
    features, targets, masks, names, reference = [], [], [], [], []
    for row in rows:
        case = row["pose_id"]
        with np.load(out / "runtime_features" / f"{case}.npz") as x:
            f = x["features"]
        with np.load(out / "training_labels" / f"{case}.npz") as y:
            features.append(f.reshape(-1, f.shape[-1]))
            targets.append(y["target"].reshape(-1, 3))
            masks.append(y["mask"].reshape(-1, 3))
            reference.append(y["reference_uv"].reshape(-1, 2))
        names.extend([case] * f.shape[0] * f.shape[1])
    return (np.concatenate(features), np.concatenate(targets),
            np.concatenate(masks), np.asarray(names), np.concatenate(reference))


def predict(state, features):
    model = SharedCalibrator()
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(features).float()).numpy()


def infer_runtime(contract, vertices, faces, state, *, offset=True, weight=True):
    """Inference takes detector observations and CAD, never a scoring package."""
    features, frames, _ = runtime_features(contract, vertices, faces)
    prediction = predict(state, features.reshape(-1, 26)).reshape(*features.shape[:2], 3)
    return apply_predictions(contract, frames, prediction, offset=offset, weight=weight)


def infer_case(case, weights, output):
    row = next(row for row in load_roster() if row["pose_id"] == case)
    case_dir, contract = case_data(row)
    runtime = load_runtime(case_dir)
    cad = surface_regions(Path(runtime["inputs"]["cad"]),
                          Path(runtime["inputs"]["surfaces"]))[:2]
    state = torch.load(weights, map_location="cpu", weights_only=True)
    updated = infer_runtime(contract, *cad, state)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "calibrated_observations.npz",
                        uv_px=updated.uv_px, valid=updated.valid,
                        raw_confidence=updated.raw_confidence,
                        final_reliability=updated.final_reliability,
                        K=np.stack([c.K for c in updated.cameras]),
                        R=np.stack([c.R for c in updated.cameras]),
                        t_m=np.stack([c.t for c in updated.cameras]))
    receipt = {"case": case, "weights_sha256": sha(weights),
               "input_observations_sha256": sha(case_dir / "observations/observations.json"),
               "cad_sha256": sha(runtime["inputs"]["cad"]),
               "output_sha256": sha(output / "calibrated_observations.npz"),
               "contract": updated.receipt()}
    (output / "inference_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def pixel_score(pred, names, rows, out, *, selected):
    # Reference projection is scoring-only and never fed to a predictor.
    errors, hip_errors = [], []
    for row in rows:
        case = row["pose_id"]
        if case not in selected:
            continue
        index = np.flatnonzero(names == case)
        case_dir, contract = case_data(row)
        frames = [__import__("calibrated_pose.features", fromlist=["torso_frame"]).torso_frame(
            contract.uv_px[v], contract.valid[v]) for v in range(3)]
        updated = apply_predictions(contract, frames, pred[index].reshape(3, 12, 3))
        with np.load(out / "training_labels" / f"{case}.npz") as labels:
            ref = labels["reference_uv"]
        delta = np.linalg.norm(updated.uv_px - ref, axis=-1)
        mask = contract.valid & np.isfinite(delta)
        errors.extend(delta[mask].tolist())
        hip_errors.extend(delta[:, 6:8][mask[:, 6:8]].tolist())
    return {"mean_px": float(np.mean(errors)), "median_px": float(np.median(errors)),
            "hip_mean_px": float(np.mean(hip_errors)),
            "hip_median_px": float(np.median(hip_errors)), "slots": len(errors)}


def simple_predictions(out, rows, train_ids, eval_ids):
    local, masks = [], []
    for row in rows:
        if row["pose_id"] not in train_ids:
            continue
        with np.load(out / "training_labels" / f"{row['pose_id']}.npz") as data:
            local.append(data["target"][..., :2])
            masks.append(data["mask"][..., :2])
    means = simple_offset(np.stack(local), np.stack(masks))
    result = {}
    for case in eval_ids:
        result[case] = np.zeros((3, 12, 3), dtype=np.float32)
        result[case][..., :2] = means
    return result


def train(out, protocol):
    rows = load_roster()
    train_rows = [row for row in rows if row["split"] == "train"]
    dev_rows = [row for row in rows if row["split"] != "train"]
    folds = group_folds(train_rows)
    if folds != [protocol["folds"][str(i)] for i in range(5)]:
        raise ValueError("grouped folds disagree with preregistration")
    features, targets, masks, names, ref = load_arrays(out, train_rows)
    weight_dir = out / "weights"
    weight_dir.mkdir(exist_ok=True)
    pred_dir = out / "predictions"
    pred_dir.mkdir(exist_ok=True)
    curves = {step: {"oof_errors": [], "in_fold_errors": []} for step in CHECKPOINTS}
    simple = {}
    traces = {}
    oof = {step: {} for step in CHECKPOINTS}
    infold = {step: {} for step in CHECKPOINTS}
    for fold, eval_ids in enumerate(folds):
        train_ids = set(names) - set(eval_ids)
        snapshots, trace = train_model(features, targets, masks, names, train_ids,
                                       seed=1701, steps=300)
        traces[str(fold)] = trace
        simple.update(simple_predictions(out, train_rows, train_ids, eval_ids))
        for step in CHECKPOINTS:
            torch.save(snapshots[step], weight_dir / f"fold{fold}-step{step}.pt")
            for row in train_rows:
                case = row["pose_id"]
                with np.load(out / "runtime_features" / f"{case}.npz") as data:
                    p = predict(snapshots[step], data["features"].reshape(-1, 26)).reshape(3, 12, 3)
                if case in eval_ids:
                    oof[step][case] = p
                else:
                    infold[step][f"fold{fold}:{case}"] = p
        print(json.dumps({"fold_complete": fold, "held_out": eval_ids}), flush=True)
    all_train = set(names)
    for step in CHECKPOINTS:
        # Score OOF and in-fold with immutable reference projections.
        oof_errors, train_errors = [], []
        for label, candidates, collector in (("oof", oof[step], oof_errors),
                                             ("in_fold", infold[step], train_errors)):
            for key, pred in candidates.items():
                case = key.split(":")[-1]
                row = next(r for r in train_rows if r["pose_id"] == case)
                case_dir, contract = case_data(row)
                from calibrated_pose.features import torso_frame
                frames = [torso_frame(contract.uv_px[v], contract.valid[v]) for v in range(3)]
                updated = apply_predictions(contract, frames, pred)
                with np.load(out / "training_labels" / f"{case}.npz") as labels:
                    ref = labels["reference_uv"]
                delta = np.linalg.norm(updated.uv_px - ref, axis=-1)
                collector.extend(delta[contract.valid & np.isfinite(delta)].tolist())
        curves[step] = {"oof_mean_px": float(np.mean(oof_errors)),
                        "oof_median_px": float(np.median(oof_errors)),
                        "in_fold_mean_px": float(np.mean(train_errors)),
                        "in_fold_median_px": float(np.median(train_errors))}
    selected = choose_step(curves)
    final, final_trace = train_model(features, targets, masks, names, all_train,
                                     seed=1701, steps=selected)
    torch.save(final[selected], weight_dir / "final-selected.pt")
    dev_prediction = {}
    for row in dev_rows:
        case = row["pose_id"]
        with np.load(out / "runtime_features" / f"{case}.npz") as data:
            dev_prediction[case] = predict(final[selected],
                data["features"].reshape(-1, 26)).reshape(3, 12, 3)
    simple.update(simple_predictions(out, train_rows, all_train,
                                     [r["pose_id"] for r in dev_rows]))
    import pickle
    with (pred_dir / "predictions.pkl").open("wb") as stream:
        pickle.dump({"oof": oof, "in_fold": infold, "simple": simple,
                     "development": dev_prediction}, stream)
    selection = {"selected_step": selected, "selection_uses": "20 train OOF only",
                 "curves": curves, "folds": folds, "trace": traces,
                 "final_trace": final_trace,
                 "final_weight_sha256": sha(weight_dir / "final-selected.pt"),
                 "parameter_count": sum(p.numel() for p in SharedCalibrator().parameters())}
    (out / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(json.dumps({"selected_step": selected, "curves": curves}), flush=True)


def score_case(row, prediction, arm, out, *, hip_factor=0.12):
    """Each trial uses one frozen detector contract and the unchanged A solver."""
    from calibrated_pose.eval26 import fit_image_only
    from calibrated_pose.features import torso_frame
    from video_guided_pose.observations.keypoints import POINT_NAMES
    case_dir, contract = case_data(row)
    frames = [torso_frame(contract.uv_px[v], contract.valid[v]) for v in range(3)]
    mode_offset = arm not in ("Raw_A", "Calib_Weight_Only")
    mode_weight = arm in ("Calib_Weight_Only", "Calib_Full", "Calib_Full_Hip1")
    updated = apply_predictions(contract, frames, prediction,
                                 offset=mode_offset, weight=mode_weight)
    results = triangulate(list(updated.cameras), updated.uv_px,
                          updated.final_reliability, updated.effective_valid())
    with np.load(Path(row["case_dir"]) / "scoring/truth_geometry.npz") as truth_data:
        truth = dict(truth_data)
    with np.load(out / "training_labels" / f"{row['pose_id']}.npz") as labels:
        reference = labels["reference_uv"]
    delta = np.linalg.norm(updated.uv_px - reference, axis=-1)
    mask = updated.valid & np.isfinite(delta)
    hip_mask = mask[:, 6:8]
    layer2d = {"mean_px": float(np.mean(delta[mask])),
               "median_px": float(np.median(delta[mask])),
               "hip_mean_px": float(np.mean(delta[:, 6:8][hip_mask])),
               "hip_median_px": float(np.median(delta[:, 6:8][hip_mask]))}
    receipt = {"case": row["pose_id"], "split": row["split"], "arm": arm,
               "hip_factor": hip_factor, "observation_2d": layer2d,
               "triangulation": observation_layer(results, truth),
               "g1": None, "contour": None, "failure": None}
    body = BodyModel(TEMPLATE)
    try:
        q, t = initial_pose(body, results)
        if q is None:
            receipt["failure"] = "initial_pose"
            return receipt
        targets = updated.fitting_targets(results)
        if hip_factor != 0.12:
            hip_ids = [JOINT_IDS[6], JOINT_IDS[7]]
            indices = (targets.joint_indices == hip_ids[0]) | (targets.joint_indices == hip_ids[1])
            targets.weights[indices] *= hip_factor / 0.12
        fitted, shift = optimize(body, targets, torch.from_numpy(q), torch.from_numpy(t),
                                 mode="image_only")
        q, t = fitted.numpy(), shift.numpy()
        geom = forward(body, q, t, np.eye(4))
        receipt["g1"] = score(geom["joints"], truth)
        runtime = load_runtime(case_dir)
        masks = load_masks(case_dir, updated.cameras, runtime.get("quality", {}))
        cad = surface_regions(Path(runtime["inputs"]["cad"]),
                              Path(runtime["inputs"]["surfaces"]))[:2]
        if masks:
            from azimuth.silhouette import SilhouetteFitter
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


def score_all(out, protocol):
    import pickle
    rows = load_roster()
    with (out / "predictions/predictions.pkl").open("rb") as stream:
        predictions = pickle.load(stream)
    selected = json.loads((out / "selection.json").read_text())["selected_step"]
    ledger = out / "score_results.jsonl"
    done = set()
    if ledger.exists():
        done = {(r["case"], r["arm"], r["checkpoint"], r["scope"])
                for r in (json.loads(line) for line in ledger.read_text().splitlines())}
    def record(row, prediction, arm, checkpoint, scope, hip_factor=0.12):
        key = row["pose_id"], arm, checkpoint, scope
        if key in done:
            return
        started = time.perf_counter()
        result = score_case(row, prediction, arm, out, hip_factor=hip_factor)
        result.update(checkpoint=checkpoint, scope=scope,
                      seconds=time.perf_counter() - started)
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, default=float) + "\n")
        print(json.dumps({"scored": key, "failure": result["failure"],
                          "seconds": round(result["seconds"], 2)}), flush=True)
    zero = np.zeros((3, 12, 3))
    for row in rows:
        case = row["pose_id"]
        if row["split"] == "train":
            simple = predictions["simple"][case]
            for step in CHECKPOINTS:
                full = predictions["oof"][step][case]
                record(row, full, "Calib_Full", step, "oof_curve")
            learned = predictions["oof"][selected][case]
            scope = "oof_selected"
        else:
            simple = predictions["simple"][case]
            learned = predictions["development"][case]
            scope = "development"
        record(row, simple, "Simple_Offset", selected, scope)
        record(row, learned, "Calib_Offset_Only", selected, scope)
        record(row, learned, "Calib_Weight_Only", selected, scope)
        record(row, learned, "Calib_Full", selected, scope)
    # Fold-in full curves are explicitly separate from OOF and never select weights.
    for step in CHECKPOINTS:
        for key, prediction in predictions["in_fold"][step].items():
            row = next(r for r in rows if r["pose_id"] == key.split(":")[1])
            record(row, prediction, "Calib_Full", step, f"in_fold_{key.split(':')[0]}")


def hip_ablation(out):
    """Inference-only G1 hip-weight comparison after OOF trigger is recorded."""
    import pickle
    summary = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    if not summary["hip_ablation_trigger"]:
        (out / "hip-ablation.json").write_text(json.dumps({"triggered": False}), encoding="utf-8")
        return
    with (out / "predictions/predictions.pkl").open("rb") as stream:
        predictions = pickle.load(stream)
    selected = summary["selected_step"]
    rows = load_roster()
    receipts = []
    for row in rows:
        case = row["pose_id"]
        full = (predictions["oof"][selected][case] if row["split"] == "train"
                else predictions["development"][case])
        for label, prediction in (("Simple_Offset_Hip1", predictions["simple"][case]),
                                  ("Calib_Full_Hip1", full)):
            result = score_case(row, prediction, label, out, hip_factor=1.0)
            receipts.append(result)
            print(json.dumps({"hip_ablation": case, "arm": label,
                              "failure": result["failure"]}), flush=True)
    (out / "hip-ablation.json").write_text(json.dumps({"triggered": True,
        "receipts": receipts}, default=float), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("compile", "train", "score", "hip", "infer"), required=True)
    parser.add_argument("--case", default=None)
    parser.add_argument("--weights", type=Path, default=None)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    protocol = read_protocol(args.output)
    if args.phase == "compile":
        compile_dataset(args.output, protocol)
    elif args.phase == "train":
        train(args.output, protocol)
    elif args.phase == "score":
        score_all(args.output, protocol)
    elif args.phase == "hip":
        hip_ablation(args.output)
    else:
        if not args.case or args.weights is None:
            parser.error("infer requires --case and --weights")
        infer_case(args.case, args.weights, args.output / "inference" / args.case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
